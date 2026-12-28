// High-FPS Utility AI + Dynamic Team Role & Support-Spot System for outfield bots
// Zero per-frame GC allocations: pre-allocated 7x5 spot grid and reusable scratch buffers.
import {
  PHYSICS,
  TIMINGS,
  isInOpponentPenaltyBox,
} from './constants.js?v=20261228_loftpass_training_desc';
import {
  buildPlanFromAim,
  clamp,
  computeGoalAngleDeg,
  dist2D,
  lerp,
  minDistToCurve,
  minDistToSegment,
  resolveCornerBevel,
} from './math.js?v=20261228_loftpass_training_desc';

const GRID_COLS = 7;
const GRID_ROWS = 5;
const GRID_TOTAL = GRID_COLS * GRID_ROWS; // 35 pre-allocated Support Spots

const DRIBBLE_ANGLES = [0, 0.42, -0.42, 0.87, -0.87, 1.38, -1.38];
const SHOT_STRIKES = [
  [0, 0],
  [0.58, 0.12],
  [-0.58, 0.12],
  [0.28, 0.55],
  [-0.28, 0.55],
  [0, -0.66],
];
const PASS_STRIKES = [
  [0, 0],
  [0.56, 0],
  [-0.56, 0],
  [0, -0.74],
];

// Reusable difficulty profiles (no object allocation during hot ticks)
const PROFILE_EASY = {
  tier: 'easy',
  tickInterval: 0.26,
  scoreNoise: 14,
  pressFactor: 0.84,
  cornerAimSpread: 0.62,
  hysteresisBonus: 12,
  commitWindow: 0.34,
  ftsProb: 0.62,
};
const PROFILE_MEDIUM = {
  tier: 'medium',
  tickInterval: 0.16,
  scoreNoise: 7,
  pressFactor: 0.94,
  cornerAimSpread: 0.74,
  hysteresisBonus: 11,
  commitWindow: 0.3,
  ftsProb: 0.82,
};
const PROFILE_HARD = {
  tier: 'hard',
  tickInterval: 0.12,
  scoreNoise: 2,
  pressFactor: 1.0,
  cornerAimSpread: 0.84,
  hysteresisBonus: 10,
  commitWindow: 0.26,
  ftsProb: 0.94,
};

/**
 * Returns the Utility AI difficulty profile for a given team.
 * Blue AI teammates always use the balanced baseline (1.0) so human teammates stay reliable.
 */
export function getDifficultyProfile(aiDifficulty, team = 'red') {
  const d = team === 'blue' ? 1.0 : clamp(Number(aiDifficulty) || 1.0, 0.75, 1.35);
  if (d <= 0.9) return PROFILE_EASY;
  if (d < 1.12) return PROFILE_MEDIUM;
  return PROFILE_HARD;
}

export class OutfieldUtilityAI {
  constructor(pitch) {
    this.pitchHalfL = 0;
    this.pitchHalfW = 0;
    this.spotGrid = new Array(GRID_TOTAL);
    for (let i = 0; i < GRID_TOTAL; i++) {
      this.spotGrid[i] = { x: 0, z: 0, score: 0, taken: false };
    }
    this._spotOrder = new Int32Array(GRID_TOTAL);
    for (let i = 0; i < GRID_TOTAL; i++) this._spotOrder[i] = i;

    // Pre-allocated scratch collections (reused with .length = 0)
    this._teamOut = [];
    this._oppOut = [];
    this._remaining = [];
    this._takenX = new Float32Array(12);
    this._takenZ = new Float32Array(12);
    this._takenCount = 0;
    this._unmarkedOpps = [];
    this._assignedOpps = new Set();
    this._hasCentralCover = false;
    this._roleMap = new Map();
    this._ballPred = { x: 0, z: 0 };
    this._scratchTarget = { x: 0, z: 0 };
    this._scratchAlt = { x: 0, z: 0 };
    this._scratchDest = { x: 0, z: 0 };
    this._scratchP0 = { x: 0, z: 0 };
    this._dribDir = { x: 1, z: 0 };
    this._dribEnd = { x: 0, z: 0 };
    this._passP0 = { x: 0, z: 0 };
    this._passP2 = { x: 0, z: 0 };
    this._lastChosenAction = null;
    this._lastPassTargetMate = null;
    this._scratchFracsShort = [1.0, 0.92];
    this._scratchFracsLong = [1.0, 0.92, 0.84, 0.76, 0.68, 0.56];
    this._scratchFracsFts = [0];
    this._scratchFracsNoPlan = [1.0];
    this._shotTargets = [0, 0, 0];
    this._lastEvalTime = { blue: -999, red: -999 };
    this._lastTurnSeen = { blue: -1, red: -1 };
    this._ctx = {
      team: 'blue',
      attackDir: 1,
      pitchLen: 28,
      ownGoalX: -14,
      oppGoalX: 14,
      owner: null,
      oppGk: null,
      ownTeamHasBall: false,
      oppTeamHasBall: false,
      ballPred: this._ballPred,
      teamOutfield: this._teamOut,
      oppOutfield: this._oppOut,
      profile: PROFILE_MEDIUM,
      presser: null,
      humanHalf: 0,
      carrierIntent: 'none',
      passTargetBot: null,
      passPlan: null,
      supportOutletIndex: 0,
    };

    if (pitch) this._rebuildSpotGrid(pitch);
  }

  resetTimers() {
    this._lastEvalTime.blue = -999;
    this._lastEvalTime.red = -999;
    this._lastTurnSeen.blue = -1;
    this._lastTurnSeen.red = -1;
  }

  _rebuildSpotGrid(pitch) {
    this.pitchHalfL = pitch.halfL;
    this.pitchHalfW = pitch.halfW;
    const minX = -pitch.halfL + 2.2;
    const maxX = pitch.halfL - 2.2;
    const minZ = -pitch.halfW + 1.6;
    const maxZ = pitch.halfW - 1.6;
    const safeBumperPad = PHYSICS.BALL_RADIUS + 1.0;

    let idx = 0;
    for (let c = 0; c < GRID_COLS; c++) {
      const fx = GRID_COLS > 1 ? c / (GRID_COLS - 1) : 0.5;
      const gx = minX + (maxX - minX) * fx;
      for (let r = 0; r < GRID_ROWS; r++) {
        const fz = GRID_ROWS > 1 ? r / (GRID_ROWS - 1) : 0.5;
        const gz = minZ + (maxZ - minZ) * fz;
        const bev = resolveCornerBevel(gx, gz, pitch, safeBumperPad);
        const spot = this.spotGrid[idx++];
        spot.x = clamp(bev.hit ? bev.x : gx, minX, maxX);
        spot.z = clamp(bev.hit ? bev.z : gz, minZ, maxZ);
        spot.score = 0;
        spot.taken = false;
      }
    }
  }

  _isHumanTargetingBall(player, bx, bz) {
    if (!player || player.isBot || !player.plan || player.plan.action !== 'move') return false;
    const p2 = player.plan.p2;
    if (dist2D(p2.x, p2.z, bx, bz) <= 2.8) return true;
    const p0 = player.plan.p0;
    return minDistToSegment(p0.x, p0.z, p2.x, p2.z, bx, bz) <= 1.9;
  }

  _getHumanHalfSign(teamOut) {
    for (let i = 0; i < teamOut.length; i++) {
      const h = teamOut[i];
      if (!h.isBot && h.role === 'outfield') {
        const refZ =
          h.plan && h.plan.p2 && (h.plan.action === 'move' || h.plan.action === 'dribble')
            ? h.plan.p2.z
            : h.z;
        if (Math.abs(refZ) < 0.35) return h.z < 0 ? -1 : h.z > 0 ? 1 : 0;
        return refZ < 0 ? -1 : 1;
      }
    }
    return 0;
  }

  _addTakenTarget(x, z) {
    if (this._takenCount >= this._takenX.length) return;
    this._takenX[this._takenCount] = x;
    this._takenZ[this._takenCount] = z;
    this._takenCount += 1;
  }

  _populateContext(sim, team) {
    const pitch = sim.pitch;
    if (pitch.halfL !== this.pitchHalfL || pitch.halfW !== this.pitchHalfW) {
      this._rebuildSpotGrid(pitch);
    }
    this._teamOut.length = 0;
    this._oppOut.length = 0;
    let oppGk = null;

    const players = sim.players;
    for (let i = 0; i < players.length; i++) {
      const p = players[i];
      if (p.team === team) {
        if (p.role === 'outfield') this._teamOut.push(p);
      } else {
        if (p.role === 'outfield') this._oppOut.push(p);
        else if (p.role === 'gk') oppGk = p;
      }
    }

    const owner = sim.ball.ownerId ? sim.getPlayer(sim.ball.ownerId) : null;
    const attackDir = sim.getTeamAttackDir(team);
    const ballPred = this._ballPred;
    ballPred.x = clamp(sim.ball.x + (owner ? 0 : sim.ball.vx * 0.38), -pitch.halfL + 1.2, pitch.halfL - 1.2);
    ballPred.z = clamp(sim.ball.z + (owner ? 0 : sim.ball.vz * 0.38), -pitch.halfW + 1.2, pitch.halfW - 1.2);

    const ctx = this._ctx;
    ctx.team = team;
    ctx.attackDir = attackDir;
    ctx.pitchLen = pitch.halfL * 2;
    ctx.ownGoalX = -attackDir * pitch.halfL;
    ctx.oppGoalX = attackDir * pitch.halfL;
    ctx.owner = owner;
    ctx.oppGk = oppGk;
    ctx.ownTeamHasBall = Boolean(owner && owner.team === team);
    ctx.oppTeamHasBall = Boolean(owner && owner.team !== team);
    ctx.profile = getDifficultyProfile(sim.aiDifficulty, team);
    ctx.presser = null;
    ctx.humanHalf = this._getHumanHalfSign(this._teamOut);
    ctx.carrierIntent = 'none';
    ctx.passTargetBot = null;
    ctx.passPlan = null;
    ctx.supportOutletIndex = 0;
    return ctx;
  }

  /**
   * Main throttled entry point called during PLAN phase.
   * Respects per-team difficulty tickInterval when force === false.
   */
  computeTeamPlans(sim, onlyTeam = null, force = true) {
    const tCount = onlyTeam ? 1 : 2;
    for (let ti = 0; ti < tCount; ti++) {
      const team = onlyTeam || (ti === 0 ? 'blue' : 'red');
      const profile = getDifficultyProfile(sim.aiDifficulty, team);
      const turnChanged = this._lastTurnSeen[team] !== sim.turnNumber;
      const elapsedSince = sim.simTime - this._lastEvalTime[team];
      if (!force && !turnChanged && elapsedSince < profile.tickInterval) {
        continue;
      }
      this._lastEvalTime[team] = sim.simTime;
      this._lastTurnSeen[team] = sim.turnNumber;

      const ctx = this._populateContext(sim, team);
      const teamOut = this._teamOut;
      if (teamOut.length === 0) continue;

      this._assignRoles(sim, ctx);

      // Reset spot taken flags & seed taken list with human destinations (plus ball carrier if human)
      for (let i = 0; i < GRID_TOTAL; i++) this.spotGrid[i].taken = false;
      this._takenCount = 0;
      this._assignedOpps.clear();
      this._hasCentralCover = false;

      for (let i = 0; i < teamOut.length; i++) {
        const p = teamOut[i];
        if (!p.isBot && p.plan && p.plan.p2) {
          // CRITICAL: Never add a human carrier's pass/shoot target p2 as a repulsion obstacle!
          // Otherwise teammates flee from the exact spot the player is passing to.
          if (p.plan.action === 'move' || p.plan.action === 'dribble') {
            this._addTakenTarget(p.plan.p2.x, p.plan.p2.z);
          } else {
            this._addTakenTarget(p.x, p.z);
          }
        } else if (ctx.owner && ctx.owner.id === p.id && !p.isBot) {
          this._addTakenTarget(p.x, p.z);
        }
      }

      // Pass 1: Plan ALL off-ball bots first so their destinations are visible to the ball carrier
      let carrierBot = null;
      const roles = this._roleMap;

      // Plan presser/interceptor/receive_pass first so cover/support bots respect their lanes & spots
      for (let pass = 0; pass < 2; pass++) {
        for (let i = 0; i < teamOut.length; i++) {
          const p = teamOut[i];
          const role = roles.get(p.id) || 'support';
          p.aiRole = role;
          if (!p.isBot) continue;

          if (sim.ball.ownerId === p.id) {
            carrierBot = p;
            continue;
          }

          const isPrimary = role === 'presser' || role === 'interceptor' || role === 'receive_pass';
          if ((pass === 0 && !isPrimary) || (pass === 1 && isPrimary)) continue;

          let plan = null;
          if (role === 'receive_pass') {
            plan = this._planReceivePass(sim, p, ctx.passPlan);
          } else if (role === 'presser') {
            plan = this._planPresser(sim, p, ctx);
          } else if (role === 'interceptor') {
            plan = this._planInterceptor(sim, p, ctx);
          } else if (role === 'cover') {
            plan = this._planCoverBot(sim, p, ctx);
          } else {
            plan = this._planSupportBot(sim, p, ctx);
          }

          if (!plan) {
            this._scratchDest.x = p.x + ctx.attackDir * 2.2;
            this._scratchDest.z = p.z;
            plan = this._buildBotMovePlan(sim, p, this._scratchDest, ctx.attackDir, 0);
          }
          p.plan = plan;
          p.ready = true;
          if (plan && plan.p2) {
            this._addTakenTarget(plan.p2.x, plan.p2.z);
          }
        }
      }

      // Pass 2: Ball-carrying bot runs the 4-action Utility AI Decision Brain
      if (carrierBot) {
        const carrierPlan = this._runBallCarrierUtility(sim, carrierBot, ctx);
        carrierBot.plan = carrierPlan;
        carrierBot.ready = true;
        // If AI carrier chose a pass, immediately lock the target bot into RECEIVE_PASS on the pass target
        if (
          this._lastChosenAction === 'pass' &&
          this._lastPassTargetMate &&
          this._lastPassTargetMate.isBot &&
          this._lastPassTargetMate.id !== carrierBot.id &&
          carrierPlan &&
          carrierPlan.p2
        ) {
          const rx = this._lastPassTargetMate;
          const keepFts = rx.plan && rx.plan.action === 'first_time_shot';
          rx.aiRole = 'receive_pass';
          if (!keepFts) {
            rx.plan = this._planReceivePass(sim, rx, carrierPlan);
            rx.ready = true;
          }
        }
      }
    }
  }

  /**
   * Public wrapper for direct/test invocation of the ball-carrier Utility AI brain.
   */
  planBallCarrier(sim, bot, extCtx = null) {
    const team = bot.team || 'blue';
    const ctx = this._populateContext(sim, team);
    if (extCtx && (extCtx.attackDir === 1 || extCtx.attackDir === -1)) {
      ctx.attackDir = extCtx.attackDir;
      ctx.ownGoalX = -ctx.attackDir * sim.pitch.halfL;
      ctx.oppGoalX = ctx.attackDir * sim.pitch.halfL;
    }
    return this._runBallCarrierUtility(sim, bot, ctx);
  }

  // ==================== DYNAMIC TEAM ROLE ASSIGNMENT ====================
  _assignRoles(sim, ctx) {
    const roles = this._roleMap;
    roles.clear();
    const teamOut = this._teamOut;
    const n = teamOut.length;
    if (n === 0) return;

    const owner = ctx.owner;
    const bp = ctx.ballPred;

    // 1. Own team has possession (Attacking): distinguish Kickoff, PASS vs DRIBBLE vs SHOOT intent
    if (ctx.ownTeamHasBall) {
      let carrier = owner && owner.role === 'outfield' ? owner : null;
      if (carrier) {
        roles.set(carrier.id, 'carrier');
        ctx.presser = carrier;
      }

      // Explicit Kickoff (Santra) AI rule: lock closest trailing/lateral outfield teammate into RECEIVE_PASS
      if (sim.isKickoffTurn && carrier && carrier.isBot && n >= 2) {
        let kickMate = null;
        let bestKickScore = Infinity;
        for (let i = 0; i < n; i++) {
          const m = teamOut[i];
          if (m.id === carrier.id) continue;
          const d = dist2D(carrier.x, carrier.z, m.x, m.z);
          const forwardPenalty = (m.x - carrier.x) * ctx.attackDir > 1.0 ? 4.0 : 0;
          const s = d + forwardPenalty;
          if (s < bestKickScore) {
            bestKickScore = s;
            kickMate = m;
          }
        }
        if (kickMate) {
          ctx.carrierIntent = 'pass';
          this._passP0.x = carrier.x;
          this._passP0.z = carrier.z;
          this._passP2.x = kickMate.x;
          this._passP2.z = kickMate.z;
          ctx.passPlan = { p0: this._passP0, p2: this._passP2 };
          if (kickMate.isBot) {
            ctx.passTargetBot = kickMate;
            roles.set(kickMate.id, 'receive_pass');
          }
        }
        for (let i = 0; i < n; i++) {
          const p = teamOut[i];
          if (p.id === carrier.id) continue;
          if (kickMate && kickMate.isBot && p.id === kickMate.id) continue;
          roles.set(p.id, 'support');
        }
        return;
      }

      const ownerPlan = owner ? owner.plan : null;
      if (ownerPlan && ownerPlan.action === 'pass' && ownerPlan.p2) {
        // MODE A — PASS INTENT: lock the best-aligned teammate into RECEIVE_PASS (overrides all spacing!)
        ctx.carrierIntent = 'pass';
        ctx.passPlan = ownerPlan;
        const p0 = ownerPlan.p0 || owner;
        const p2 = ownerPlan.p2;
        const pdx = p2.x - p0.x;
        const pdz = p2.z - p0.z;
        const plen = Math.hypot(pdx, pdz) || 1;
        const pux = pdx / plen;
        const puz = pdz / plen;

        let bestRx = null;
        let bestCost = Infinity;
        for (let i = 0; i < n; i++) {
          const p = teamOut[i];
          if (carrier && p.id === carrier.id) continue;
          const dEnd = dist2D(p.x, p.z, p2.x, p2.z);
          const dSeg = minDistToSegment(p0.x, p0.z, p2.x, p2.z, p.x, p.z);
          const dFromP0 = Math.max(0.5, dist2D(p0.x, p0.z, p.x, p.z));
          const align = ((p.x - p0.x) * pux + (p.z - p0.z) * puz) / dFromP0;
          const sticky = p.aiRole === 'receive_pass' ? -0.75 : 0;
          const cost = dEnd * 0.72 + dSeg * 0.55 - clamp(align, -0.5, 1.0) * 2.2 + sticky;
          if (cost < bestCost) {
            bestCost = cost;
            bestRx = p;
          }
        }
        if (bestRx && bestRx.isBot) {
          ctx.passTargetBot = bestRx;
          roles.set(bestRx.id, 'receive_pass');
        }
        for (let i = 0; i < n; i++) {
          const p = teamOut[i];
          if (carrier && p.id === carrier.id) continue;
          if (bestRx && bestRx.isBot && p.id === bestRx.id) continue;
          roles.set(p.id, 'support');
        }
        return;
      }

      // MODE B — DRIBBLE (or SHOOT) INTENT: teammates fan out into clean passing triangles
      ctx.carrierIntent = ownerPlan && ownerPlan.action === 'shoot' ? 'shoot' : 'dribble';
      for (let i = 0; i < n; i++) {
        const p = teamOut[i];
        if (!carrier || p.id !== carrier.id) {
          roles.set(p.id, 'support');
        }
      }
      return;
    }

    // 2. Defending (opponent has ball) OR Loose ball: STRICTLY 1 presser / interceptor / receive_pass
    const isIncomingOwnPass = Boolean(
      !owner &&
      sim.ball.lastTouchTeam === ctx.team &&
      sim.ball.curveAction === 'pass' &&
      Math.hypot(sim.ball.vx, sim.ball.vz) > 0.6
    );
    const refX = ctx.oppTeamHasBall && owner ? owner.x : bp.x;
    const refZ = ctx.oppTeamHasBall && owner ? owner.z : bp.z;
    const primaryRole = ctx.oppTeamHasBall ? 'presser' : (isIncomingOwnPass ? 'receive_pass' : 'interceptor');
    if (isIncomingOwnPass) {
      ctx.carrierIntent = 'pass';
      this._passP0.x = sim.ball.x;
      this._passP0.z = sim.ball.z;
      this._passP2.x = bp.x;
      this._passP2.z = bp.z;
      ctx.passPlan = { p0: this._passP0, p2: this._passP2 };
    }

    let closestAny = null;
    let closestAnyDist = Infinity;
    let closestHuman = null;
    let closestHumanDist = Infinity;
    let closestBot = null;
    let closestBotDist = Infinity;

    for (let i = 0; i < n; i++) {
      const p = teamOut[i];
      const d = dist2D(p.x, p.z, refX, refZ);
      if (d < closestAnyDist) {
        closestAnyDist = d;
        closestAny = p;
      }
      if (!p.isBot && d < closestHumanDist) {
        closestHumanDist = d;
        closestHuman = p;
      }
      if (p.isBot && d < closestBotDist) {
        closestBotDist = d;
        closestBot = p;
      }
    }

    let primary = null;
    if (
      closestHuman &&
      closestAny &&
      closestHuman.id === closestAny.id &&
      this._isHumanTargetingBall(closestHuman, refX, refZ)
    ) {
      primary = closestHuman;
    } else {
      primary = closestBot || closestAny;
    }

    roles.set(primary.id, primaryRole);
    ctx.presser = primary;
    if (primaryRole === 'receive_pass' && primary.isBot) {
      ctx.passTargetBot = primary;
    }

    if (n === 1) return;

    // Gather remaining outfielders in place
    this._remaining.length = 0;
    for (let i = 0; i < n; i++) {
      if (teamOut[i].id !== primary.id) this._remaining.push(teamOut[i]);
    }

    // Sort remaining deepest-first (smallest attackDir * x)
    const ad = ctx.attackDir;
    this._remaining.sort((a, b) => (a.x - b.x) * ad);

    if (ctx.oppTeamHasBall) {
      // Defending: ALL non-presser bots play cover / lane-blocker!
      for (let i = 0; i < this._remaining.length; i++) {
        roles.set(this._remaining[i].id, 'cover');
      }
    } else {
      // Loose ball: deepest bot holds cover shape; others take distinct Support Spots
      roles.set(this._remaining[0].id, 'cover');
      for (let i = 1; i < this._remaining.length; i++) {
        roles.set(this._remaining[i].id, 'support');
      }
    }
  }

  // ==================== OFF-BALL BEHAVIORS ====================
  /**
   * MODE A — PASS INTENT: Locked pass receiver overrides ALL spacing/repulsion/support-spot
   * wandering and steps directly onto the predicted pass landing/intercept point.
   */
  _planReceivePass(sim, bot, passPlan) {
    if (!passPlan || !passPlan.p2) {
      this._scratchDest.x = clamp(sim.ball.x + sim.ball.vx * 0.35, -sim.pitch.halfL + 1.2, sim.pitch.halfL - 1.2);
      this._scratchDest.z = clamp(sim.ball.z + sim.ball.vz * 0.35, -sim.pitch.halfW + 1.2, sim.pitch.halfW - 1.2);
      return this._buildBotMovePlan(sim, bot, this._scratchDest, this._scratchDest.x - bot.x, this._scratchDest.z - bot.z);
    }

    const p0 = passPlan.p0 || sim.ball;
    const p2 = passPlan.p2;

    // Preserve primed first_time_shot ("Gelişine Şut") inside opponent box when pass arrives near foot
    if (
      bot.plan &&
      bot.plan.action === 'first_time_shot' &&
      isInOpponentPenaltyBox(bot, sim.pitch, sim.sidesSwapped) &&
      (dist2D(bot.x, bot.z, p2.x, p2.z) <= 2.4 || minDistToSegment(p0.x, p0.z, p2.x, p2.z, bot.x, bot.z) <= 1.5)
    ) {
      bot.aiLastAction = 'first_time_shot';
      return bot.plan;
    }

    const dEnd = dist2D(bot.x, bot.z, p2.x, p2.z);
    let tx = p2.x;
    let tz = p2.z;

    if (dEnd < PHYSICS.MIN_PLAN_DIST) {
      // Already standing right on pass target: take a tiny controlled step toward the incoming ball
      const bdx = p0.x - p2.x;
      const bdz = p0.z - p2.z;
      const blen = Math.hypot(bdx, bdz) || 1;
      tx = p2.x + (bdx / blen) * 0.85;
      tz = p2.z + (bdz / blen) * 0.85;
    } else if (dEnd > PHYSICS.MAX_MOVE_DIST * 0.95) {
      // Distant lead pass: check if intercepting cleanly along the segment [0.42, 1.0] is closer
      const sdx = p2.x - p0.x;
      const sdz = p2.z - p0.z;
      const lenSq = sdx * sdx + sdz * sdz;
      if (lenSq > 1e-4) {
        const t = clamp(((bot.x - p0.x) * sdx + (bot.z - p0.z) * sdz) / lenSq, 0.42, 1.0);
        const qx = p0.x + sdx * t;
        const qz = p0.z + sdz * t;
        if (dist2D(bot.x, bot.z, qx, qz) <= PHYSICS.MAX_MOVE_DIST * 0.92) {
          tx = lerp(qx, p2.x, 0.35);
          tz = lerp(qz, p2.z, 0.35);
        }
      }
    }

    const padX = sim.pitch.halfL - PHYSICS.PLAYER_RADIUS - 0.55;
    const padZ = sim.pitch.halfW - PHYSICS.PLAYER_RADIUS - 0.55;
    tx = clamp(tx, -padX, padX);
    tz = clamp(tz, -padZ, padZ);

    bot.aiLastAction = 'receive_pass';
    bot.aiTargetSpotX = tx;
    bot.aiTargetSpotZ = tz;
    bot.aiSpotCommitUntil = sim.simTime + 0.3;

    this._scratchDest.x = tx;
    this._scratchDest.z = tz;
    return this._buildBotMovePlan(sim, bot, this._scratchDest, tx - bot.x, tz - bot.z);
  }

  _planPresser(sim, bot, ctx) {
    const owner = ctx.owner;
    const ad = ctx.attackDir;
    const ownGoalX = ctx.ownGoalX;
    const is2v2 = ctx.teamOutfield.length === 1;

    if (!owner) return this._planInterceptor(sim, bot, ctx);

    if (is2v2) {
      const oppDist = Math.abs(owner.x - ownGoalX);
      const cutFactor = oppDist < sim.pitch.halfL * 0.95 ? 0.3 : 0.2;
      this._scratchDest.x = lerp(owner.x, ownGoalX, cutFactor);
      this._scratchDest.z = owner.z * (1 - cutFactor * 0.65);
      return this._buildBotMovePlan(sim, bot, this._scratchDest, ownGoalX - bot.x, -bot.z);
    }

    // Step goal-side toward opponent carrier proportional to difficulty pressFactor
    const pf = ctx.profile.pressFactor;
    const goalSideX = owner.x - ad * 0.85;
    const goalSideZ = owner.z * 0.94;
    this._scratchDest.x = lerp(bot.x, goalSideX, clamp(pf + 0.08, 0.72, 1.0));
    this._scratchDest.z = lerp(bot.z, goalSideZ, clamp(pf + 0.08, 0.72, 1.0));
    return this._buildBotMovePlan(sim, bot, this._scratchDest, owner.x - bot.x, owner.z - bot.z);
  }

  _planInterceptor(sim, bot, ctx) {
    const ball = sim.ball;
    const curDist = dist2D(bot.x, bot.z, ball.x, ball.z);
    const t = clamp(curDist / PHYSICS.PLAYER_RUN_SPEED, 0.15, 0.72);
    let tx = clamp(ball.x + ball.vx * t, -sim.pitch.halfL + 1.2, sim.pitch.halfL - 1.2);
    let tz = clamp(ball.z + ball.vz * t, -sim.pitch.halfW + 1.2, sim.pitch.halfW - 1.2);
    if (dist2D(bot.x, bot.z, tx, tz) < 1.35) {
      tx = clamp(tx + ctx.attackDir * 1.4, -sim.pitch.halfL + 1.2, sim.pitch.halfL - 1.2);
    }
    this._scratchDest.x = tx;
    this._scratchDest.z = tz;
    return this._buildBotMovePlan(sim, bot, this._scratchDest, tx - bot.x, tz - bot.z);
  }

  _planCoverBot(sim, bot, ctx) {
    const ad = ctx.attackDir;
    const pitchLen = ctx.pitchLen;
    const ownGoalX = ctx.ownGoalX;
    const bp = ctx.ballPred;
    const owner = ctx.owner;
    const oppOut = ctx.oppOutfield;
    const presser = ctx.presser;

    // Only secondary cover bots mark passing lanes once the central danger zone is covered
    const hasCentralCover = this._hasCentralCover;

    // 1. Secondary cover bots block passing lanes to dangerous unmarked opponents!
    if (hasCentralCover && ctx.oppTeamHasBall && owner) {
      this._unmarkedOpps.length = 0;
      for (let i = 0; i < oppOut.length; i++) {
        const opp = oppOut[i];
        if (opp.id === owner.id || this._assignedOpps.has(opp.id)) continue;
        this._unmarkedOpps.push(opp);
      }
      if (this._unmarkedOpps.length > 0) {
        this._unmarkedOpps.sort((a, b) => Math.abs(a.x - ownGoalX) - Math.abs(b.x - ownGoalX));
        const targetOpp = this._unmarkedOpps[0];
        this._assignedOpps.add(targetOpp.id);
        let lx = lerp(targetOpp.x, owner.x, 0.38);
        let lz = lerp(targetOpp.z, owner.z, 0.38);
        // Bias slightly goal-side to protect central danger zone
        lx = lerp(lx, ownGoalX, 0.14);
        lz *= 0.9;
        // Enforce >= 3.6 spacing from already-assigned teammates
        for (let i = 0; i < this._takenCount; i++) {
          const dx = lx - this._takenX[i];
          const dz = lz - this._takenZ[i];
          const d = Math.hypot(dx, dz);
          if (d < 3.6) {
            const nx = d > 1e-4 ? dx / d : -ad;
            const nz = d > 1e-4 ? dz / d : (targetOpp.z >= 0 ? 1 : -1);
            lx = this._takenX[i] + nx * 3.8;
            lz = this._takenZ[i] + nz * 3.8;
          }
        }
        this._scratchDest.x = lx;
        this._scratchDest.z = lz;
        return this._buildBotMovePlan(sim, bot, this._scratchDest, ownGoalX - bot.x, -bot.z);
      }
    }

    // 2. Central danger-zone guard along ballPred <-> ownGoal center line
    let bestThreat = null;
    let bestThreatDist = pitchLen * 0.32;
    if (ctx.oppTeamHasBall) {
      for (let i = 0; i < oppOut.length; i++) {
        const o = oppOut[i];
        const dg = Math.abs(o.x - ownGoalX);
        if (dg < bestThreatDist) {
          bestThreatDist = dg;
          bestThreat = o;
        }
      }
    }

    if (bestThreat && presser && dist2D(presser.x, presser.z, bestThreat.x, bestThreat.z) > 3.5) {
      this._hasCentralCover = true;
      this._scratchDest.x = lerp(bestThreat.x, ownGoalX, 0.28);
      this._scratchDest.z = bestThreat.z * 0.72;
      return this._buildBotMovePlan(sim, bot, this._scratchDest, ownGoalX - bot.x, -bot.z);
    }

    this._hasCentralCover = true;
    const ballDistFromGoal = Math.abs(bp.x - ownGoalX);
    const anchorDepth = clamp(ballDistFromGoal * 0.42, pitchLen * 0.18, pitchLen * 0.28);
    const frac = ballDistFromGoal > 0.5 ? clamp(anchorDepth / ballDistFromGoal, 0.18, 0.52) : 0.34;
    let dx = ownGoalX + ad * anchorDepth;
    let dz = clamp(bp.z * Math.min(0.65, frac + 0.1), -sim.pitch.halfW * 0.52, sim.pitch.halfW * 0.52);

    // Ensure separation from already-assigned teammates (never clump on presser!)
    for (let i = 0; i < this._takenCount; i++) {
      const rx = dx - this._takenX[i];
      const rz = dz - this._takenZ[i];
      const d = Math.hypot(rx, rz);
      if (d < 3.6) {
        const side = dz >= this._takenZ[i] ? 1 : -1;
        dz = clamp(this._takenZ[i] + side * 3.8, -sim.pitch.halfW + 1.6, sim.pitch.halfW - 1.6);
      }
    }

    this._scratchDest.x = dx;
    this._scratchDest.z = dz;
    return this._buildBotMovePlan(sim, bot, this._scratchDest, dx - bot.x, dz - bot.z);
  }

  _planSupportBot(sim, bot, ctx) {
    const ad = ctx.attackDir;
    const owner = ctx.owner;
    const oppGk = ctx.oppGk;
    const oppOut = ctx.oppOutfield;
    const profile = ctx.profile;

    // 1. Event-Chained One-Touch Volley ("Gelişine Şut") inside opponent's penalty box
    if (
      ctx.ownTeamHasBall &&
      owner &&
      isInOpponentPenaltyBox(bot, sim.pitch, sim.sidesSwapped) &&
      dist2D(bot.x, bot.z, owner.x, owner.z) <= PHYSICS.MAX_PASS_RANGE * 0.92
    ) {
      const ownerDistToGk = oppGk ? dist2D(owner.x, owner.z, oppGk.x, oppGk.z) : 99;
      const ownerOnFlank = Math.abs(owner.z) >= sim.pitch.goalHalfW * 0.78;
      const ftsProb = (ownerDistToGk < 4.5 || ownerOnFlank) ? Math.max(profile.ftsProb, 0.92) : profile.ftsProb;
      const keptCommit = bot.aiLastAction === 'first_time_shot' && sim.simTime < (bot.aiActionCommitUntil || 0);
      if (keptCommit || Math.random() < ftsProb) {
        const tz = oppGk && oppGk.z > 0 ? -sim.pitch.goalHalfW * 0.7 : sim.pitch.goalHalfW * 0.7;
        const hx = oppGk && oppGk.z > 0 ? 0.42 : -0.42;
        const hy = Math.random() < 0.28 ? -0.35 : 0.45;
        this._scratchP0.x = bot.x;
        this._scratchP0.z = bot.z;
        this._scratchTarget.x = ctx.oppGoalX + ad * 0.6;
        this._scratchTarget.z = tz;
        const fts = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'first_time_shot', sim.pitch, hx, hy);
        if (fts) {
          bot.aiLastAction = 'first_time_shot';
          bot.aiActionCommitUntil = sim.simTime + profile.commitWindow;
          return fts;
        }
      }
    }

    // 2. Score pre-allocated 7x5 Support Spot grid (Intent-Aware: PASS follow-up vs DRIBBLE triangle)
    const isPassIntent = ctx.carrierIntent === 'pass' && Boolean(ctx.passPlan && ctx.passPlan.p2);
    const isDribbleIntent = ctx.ownTeamHasBall && !isPassIntent && Boolean(owner);
    const outletIdx = ctx.supportOutletIndex;
    ctx.supportOutletIndex += 1;

    // Anchor coordinates:
    // - PASS intent: anchor around pass landing spot (follow-up give-and-go / cutback), clear pass lane!
    // - DRIBBLE intent: read carrier position + movement/dribble vector so outlets stay reachable & open!
    let refX = ctx.ownTeamHasBall && owner ? owner.x : ctx.ballPred.x;
    let refZ = ctx.ownTeamHasBall && owner ? owner.z : ctx.ballPred.z;
    let passP0x = refX;
    let passP0z = refZ;
    let passP2x = refX;
    let passP2z = refZ;

    const dribDir = this._dribDir;
    const dribEnd = this._dribEnd;
    if (isPassIntent) {
      passP0x = ctx.passPlan.p0 ? ctx.passPlan.p0.x : refX;
      passP0z = ctx.passPlan.p0 ? ctx.passPlan.p0.z : refZ;
      passP2x = ctx.passPlan.p2.x;
      passP2z = ctx.passPlan.p2.z;
      refX = passP2x;
      refZ = passP2z;
    } else if (isDribbleIntent && owner) {
      if (owner.plan && owner.plan.action === 'dribble' && owner.plan.p2) {
        dribEnd.x = owner.plan.p2.x;
        dribEnd.z = owner.plan.p2.z;
        const ddx = dribEnd.x - owner.x;
        const ddz = dribEnd.z - owner.z;
        const dlen = Math.hypot(ddx, ddz) || 1;
        dribDir.x = ddx / dlen;
        dribDir.z = ddz / dlen;
      } else {
        const vmag = Math.hypot(owner.vx || 0, owner.vz || 0);
        if (vmag > 0.5) {
          dribDir.x = owner.vx / vmag;
          dribDir.z = owner.vz / vmag;
          dribEnd.x = clamp(owner.x + owner.vx * 0.45, -sim.pitch.halfL + 1.8, sim.pitch.halfL - 1.8);
          dribEnd.z = clamp(owner.z + owner.vz * 0.45, -sim.pitch.halfW + 1.5, sim.pitch.halfW - 1.5);
        } else {
          dribDir.x = ad;
          dribDir.z = 0;
          dribEnd.x = clamp(owner.x + ad * 2.5, -sim.pitch.halfL + 1.8, sim.pitch.halfL - 1.8);
          dribEnd.z = owner.z;
        }
      }
      refX = dribEnd.x;
      refZ = dribEnd.z;
    }
    const perpX = -dribDir.z;
    const perpZ = dribDir.x;

    const carrierWide = Math.abs(refZ) >= sim.pitch.goalHalfW * 0.72;
    const carrierNearGk = Boolean(oppGk && dist2D(refX, refZ, oppGk.x, oppGk.z) < 5.0);
    const humanHalf = ctx.humanHalf;
    const spotGrid = this.spotGrid;
    const commitActive = sim.simTime < (bot.aiSpotCommitUntil || 0);
    const maxRange = isDribbleIntent ? PHYSICS.MAX_PASS_RANGE * 0.78 : PHYSICS.MAX_PASS_RANGE * 0.92;
    const goalX = ctx.oppGoalX;
    const goalHalfW = sim.pitch.goalHalfW;

    let bestSpot = null;
    let bestScore = -9999;

    for (let i = 0; i < GRID_TOTAL; i++) {
      const s = spotGrid[i];
      if (s.taken) continue;

      const distFromCarrier = dist2D(refX, refZ, s.x, s.z);
      if (distFromCarrier < 2.4) continue;

      // Pass-lane clearance & defender openness
      let laneClear = 99;
      let oppClear = 99;
      for (let j = 0; j < oppOut.length; j++) {
        const opp = oppOut[j];
        const lc = minDistToSegment(refX, refZ, s.x, s.z, opp.x, opp.z);
        if (lc < laneClear) laneClear = lc;
        const oc = dist2D(s.x, s.z, opp.x, opp.z);
        if (oc < oppClear) oppClear = oc;
      }

      // 1) Clean Pass Lane (+35)
      let score = clamp((laneClear - 0.85) / 1.45, 0, 1) * 35;
      if (laneClear < 1.1) score -= 15;

      // 2) Openness / Space (+30)
      score += clamp((oppClear - 1.1) / 4.2, 0, 1) * 30;

      // 3) Attacking / Cutback Value (capped at +25)
      let atkVal = 0;
      const spotFwd = s.x * ad;
      const angleDeg = computeGoalAngleDeg(s.x, s.z, goalX, goalHalfW);
      if (spotFwd > -1.0) {
        atkVal += clamp((angleDeg - 15) / 30, 0, 1) * 12;
      }
      if (spotFwd > refX * ad + 0.5) {
        atkVal += 6;
      }
      if ((carrierWide || carrierNearGk) && spotFwd > sim.pitch.halfL * 0.25) {
        const oppSideZ = oppGk ? -Math.sign(oppGk.z || refZ || 1) : -Math.sign(refZ || 1);
        if (s.z * oppSideZ >= 0.4) {
          atkVal += 15;
        } else if (Math.abs(s.z - refZ) >= 2.2) {
          atkVal += 8;
        }
      }
      if (humanHalf !== 0) {
        if (s.z * humanHalf < -0.5) atkVal += 7;
        else if (s.z * humanHalf > 0.8 && Math.abs(s.x - refX) < 5.0) atkVal -= 12;
      }
      score += Math.min(25, atkVal);

      // 3b) Mode-Specific Intent Adjustments (PASS lane clearance vs DRIBBLE passing triangle)
      if (isPassIntent) {
        // Non-target teammates stay clear of the active pass corridor & landing point!
        const laneDist = minDistToSegment(passP0x, passP0z, passP2x, passP2z, s.x, s.z);
        if (laneDist < 2.4) score -= 45;
        if (dist2D(s.x, s.z, passP2x, passP2z) < 4.2) score -= 45;
      } else if (isDribbleIntent && owner) {
        // Never block the dribbler's corridor!
        if (minDistToSegment(owner.x, owner.z, dribEnd.x, dribEnd.z, s.x, s.z) < 2.2) {
          score -= 35;
        }
        const relX = s.x - dribEnd.x;
        const relZ = s.z - dribEnd.z;
        const fwdProj = relX * dribDir.x + relZ * dribDir.z;
        const latProj = Math.abs(relX * perpX + relZ * perpZ);
        if (outletIdx === 0) {
          // Option 1: Forward / diagonal / cutback outlet ahead of dribble lane
          if (fwdProj >= 1.2 && fwdProj <= 8.5 && latProj >= 2.2 && latProj <= 7.5) {
            score += 18;
          } else if (fwdProj >= 0.0 && latProj >= 1.8) {
            score += 9;
          }
        } else {
          // Option 2+: Safe lateral / trailing support triangle at playable pass distance
          if (fwdProj >= -4.5 && fwdProj <= 2.5 && latProj >= 3.2 && latProj <= 7.8 && distFromCarrier >= 3.8 && distFromCarrier <= 9.5) {
            score += 18;
          } else if (fwdProj >= -5.5 && fwdProj <= 3.5 && latProj >= 2.2) {
            score += 8;
          }
        }
      }

      // 4) Team Spacing (-40 penalty if too close to another teammate)
      let minMateDist = 99;
      for (let t = 0; t < this._takenCount; t++) {
        const md = dist2D(s.x, s.z, this._takenX[t], this._takenZ[t]);
        if (md < minMateDist) minMateDist = md;
      }
      if (minMateDist < 4.8) {
        score -= 40 * clamp((5.5 - minMateDist) / 2.2, 0.35, 1.0);
      }

      if (distFromCarrier > maxRange) score -= isDribbleIntent ? 24 : 12;
      score -= dist2D(bot.x, bot.z, s.x, s.z) * 0.45;

      // 5) Anti-Jitter Hysteresis (+profile.hysteresisBonus)
      if (commitActive && dist2D(s.x, s.z, bot.aiTargetSpotX || 0, bot.aiTargetSpotZ || 0) <= 2.4) {
        score += profile.hysteresisBonus;
      }

      s.score = score;
      if (score > bestScore) {
        bestScore = score;
        bestSpot = s;
      }
    }

    if (bestSpot) {
      // Reserve spots within 4.4 units so teammates spread into wide triangles
      for (let i = 0; i < GRID_TOTAL; i++) {
        if (dist2D(spotGrid[i].x, spotGrid[i].z, bestSpot.x, bestSpot.z) < 4.4) {
          spotGrid[i].taken = true;
        }
      }
      if (dist2D(bestSpot.x, bestSpot.z, bot.aiTargetSpotX || 0, bot.aiTargetSpotZ || 0) > 1.8) {
        bot.aiSpotCommitUntil = sim.simTime + profile.commitWindow;
      }
      bot.aiTargetSpotX = bestSpot.x;
      bot.aiTargetSpotZ = bestSpot.z;
      bot.aiLastAction = 'move';
      this._scratchDest.x = bestSpot.x;
      this._scratchDest.z = bestSpot.z;
      return this._buildBotMovePlan(sim, bot, this._scratchDest, ad, bestSpot.z >= 0 ? 0.3 : -0.3);
    }

    this._scratchDest.x = clamp(refX + ad * 3.5, -sim.pitch.halfL + 2.0, sim.pitch.halfL - 2.0);
    this._scratchDest.z = clamp((humanHalf !== 0 ? -humanHalf : (bot.z >= 0 ? 1 : -1)) * sim.pitch.halfW * 0.55, -sim.pitch.halfW + 1.6, sim.pitch.halfW - 1.6);
    return this._buildBotMovePlan(sim, bot, this._scratchDest, ad, 0);
  }

  // ==================== UTILITY AI BRAIN (BALL-CARRYING BOT) ====================
  _runBallCarrierUtility(sim, bot, ctx) {
    const ad = ctx.attackDir;
    const pitch = sim.pitch;
    const pitchLen = ctx.pitchLen;
    const goalX = ctx.oppGoalX;
    const ownGoalX = ctx.ownGoalX;
    const oppGk = ctx.oppGk;
    const opps = ctx.oppOutfield;
    const mates = ctx.teamOutfield;
    const profile = ctx.profile;

    // 0. Kickoff (Santra): always pass cleanly directly to a real teammate's feet (never empty space!)
    if (sim.isKickoffTurn) {
      if (mates.length > 1) {
        let bestMate = ctx.passTargetBot && ctx.passTargetBot.id !== bot.id ? ctx.passTargetBot : null;
        if (!bestMate) {
          let bestScore = Infinity;
          for (let i = 0; i < mates.length; i++) {
            const m = mates[i];
            if (m.id === bot.id) continue;
            const d = dist2D(bot.x, bot.z, m.x, m.z);
            const forwardPenalty = (m.x - bot.x) * ad > 1.0 ? 4.0 : 0;
            if (d + forwardPenalty < bestScore) {
              bestScore = d + forwardPenalty;
              bestMate = m;
            }
          }
        }
        if (bestMate) {
          const passDist = dist2D(bot.x, bot.z, bestMate.x, bestMate.z);
          const kickSpeed = clamp(passDist * 1.45, 7.6, 10.6);
          this._scratchP0.x = bot.x;
          this._scratchP0.z = bot.z;
          this._scratchTarget.x = bestMate.x;
          this._scratchTarget.z = bestMate.z;
          const kickPass = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'pass', pitch, 0, 0, kickSpeed);
          if (kickPass) {
            bot.aiLastAction = 'pass';
            this._lastChosenAction = 'pass';
            this._lastPassTargetMate = bestMate;
            return kickPass;
          }
        }
      } else {
        // 2v2 fallback (no other outfield teammate): clean back-pass to own GK, else controlled dribble touch
        let ownGk = null;
        for (let i = 0; i < sim.players.length; i++) {
          const pl = sim.players[i];
          if (pl.team === bot.team && pl.role === 'gk') { ownGk = pl; break; }
        }
        if (ownGk && dist2D(bot.x, bot.z, ownGk.x, ownGk.z) <= PHYSICS.MAX_PASS_RANGE * 0.9) {
          this._scratchP0.x = bot.x;
          this._scratchP0.z = bot.z;
          this._scratchTarget.x = ownGk.x;
          this._scratchTarget.z = ownGk.z;
          const backPass = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'pass', pitch, 0, 0, 9.0);
          if (backPass) {
            bot.aiLastAction = 'pass';
            this._lastChosenAction = 'pass';
            this._lastPassTargetMate = ownGk;
            return backPass;
          }
        }
        this._scratchP0.x = bot.x;
        this._scratchP0.z = bot.z;
        this._scratchTarget.x = clamp(bot.x + ad * 2.2, -pitch.halfL + 1.8, pitch.halfL - 1.8);
        this._scratchTarget.z = clamp(bot.z + 2.4, -pitch.halfW + 1.5, pitch.halfW - 1.5);
        const touch = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'dribble', pitch, 0, 0);
        if (touch) {
          bot.aiLastAction = 'dribble';
          this._lastChosenAction = 'dribble';
          this._lastPassTargetMate = null;
          return touch;
        }
      }
    }

    // Shared tactical situation metrics
    const forwardDistToGoal = (goalX - bot.x) * ad;
    const distToGoal = Math.hypot(goalX - bot.x, -bot.z);
    const goalAngleDeg = computeGoalAngleDeg(bot.x, bot.z, goalX, pitch.goalHalfW);
    const distToGk = oppGk ? dist2D(bot.x, bot.z, oppGk.x, oppGk.z) : 99;
    const gkPointBlank = Boolean(
      oppGk &&
      distToGk < 3.45 &&
      (oppGk.x - bot.x) * ad > -0.35 &&
      Math.abs(oppGk.z - bot.z) < 2.25
    );
    let frontDefenders = 0;
    let nearestOpp = 99;
    for (let i = 0; i < opps.length; i++) {
      const o = opps[i];
      const d = dist2D(bot.x, bot.z, o.x, o.z);
      if (d < nearestOpp) nearestOpp = d;
      if ((o.x - bot.x) * ad > -0.2 && d < 3.6) frontDefenders += 1;
    }

    // Evaluate all 4 Utility AI actions on a 0-100 scale
    const shootRes = this._scoreShoot(sim, bot, ctx, forwardDistToGoal, distToGoal, goalAngleDeg, distToGk, gkPointBlank);
    const passRes = this._scorePass(sim, bot, ctx, goalAngleDeg, gkPointBlank, frontDefenders, nearestOpp);
    const dribbleRes = this._scoreDribble(sim, bot, ctx, forwardDistToGoal, gkPointBlank, nearestOpp);
    const clearRes = this._scoreClearance(sim, bot, ctx, ownGoalX, frontDefenders, nearestOpp, passRes.bestSafeGroundScore);

    // Anti-jitter hysteresis (+profile.hysteresisBonus if viable >= 35) + difficulty score noise
    const noise = profile.scoreNoise;
    const commitActive = sim.simTime < (bot.aiActionCommitUntil || 0);
    const lastAct = bot.aiLastAction;

    let shootU = shootRes.score;
    let passU = passRes.score;
    let dribbleU = dribbleRes.score;
    if (noise > 0) {
      shootU += (Math.random() * 2 - 1) * noise;
      passU += (Math.random() * 2 - 1) * noise;
      dribbleU += (Math.random() * 2 - 1) * noise;
    }
    let clearU = clearRes.score;

    if (commitActive) {
      if (lastAct === 'shoot' && shootRes.score >= 35) shootU += profile.hysteresisBonus;
      else if (lastAct === 'pass' && passRes.score >= 35) passU += profile.hysteresisBonus;
      else if (lastAct === 'dribble' && dribbleRes.score >= 35) dribbleU += profile.hysteresisBonus;
    }

    bot.aiLastScores = {
      shoot: Math.round(shootRes.score),
      pass: Math.round(passRes.score),
      dribble: Math.round(dribbleRes.score),
      clearance: Math.round(clearRes.score),
    };

    let chosenAction = 'dribble';
    let chosenPlan = dribbleRes.plan;
    let bestU = dribbleRes.plan ? dribbleU : -999;

    if (passRes.plan && passU > bestU) {
      bestU = passU;
      chosenAction = 'pass';
      chosenPlan = passRes.plan;
    }
    if (shootRes.plan && shootU > bestU) {
      bestU = shootU;
      chosenAction = 'shoot';
      chosenPlan = shootRes.plan;
    }
    if (clearRes.plan && clearU > bestU) {
      bestU = clearU;
      chosenAction = 'clearance';
      chosenPlan = clearRes.plan;
    }

    if (bot.aiLastAction !== chosenAction) {
      bot.aiActionCommitUntil = sim.simTime + profile.commitWindow;
    }
    bot.aiLastAction = chosenAction;
    this._lastChosenAction = chosenAction;
    this._lastPassTargetMate = chosenAction === 'pass' ? (passRes.targetMate || null) : null;

    if (chosenPlan) return chosenPlan;
    this._scratchDest.x = bot.x + ad * 2.2;
    this._scratchDest.z = bot.z * 0.7;
    return this._buildBotMovePlan(sim, bot, this._scratchDest, ad, 0);
  }

  _scoreShoot(sim, bot, ctx, forwardDistToGoal, distToGoal, goalAngleDeg, distToGk, gkPointBlank) {
    const pitch = sim.pitch;
    const pitchLen = ctx.pitchLen;
    const ad = ctx.attackDir;
    const goalX = ctx.oppGoalX;
    const oppGk = ctx.oppGk;
    const opps = ctx.oppOutfield;
    const maxShotDist = Math.min(PHYSICS.MAX_SHOT_RANGE * 0.78, pitchLen * 0.36);

    // Strict range gate: outside realistic shooting range -> <= 5 (never shoot blindly from midfield!)
    if (forwardDistToGoal <= 0 || forwardDistToGoal > maxShotDist || distToGoal > maxShotDist * 1.06) {
      return { score: 0, plan: null };
    }

    const spread = ctx.profile.cornerAimSpread;
    const st = this._shotTargets;
    st[0] = -pitch.goalHalfW * spread;
    st[1] = pitch.goalHalfW * spread;
    st[2] = (oppGk && oppGk.z > 0 ? -1 : 1) * pitch.goalHalfW * 0.3;

    const isOneTouch = bot.aiReceivedPassTurn === sim.turnNumber;
    const onCooldown = (bot.aiShotCooldown || 0) > 0;

    let bestPlan = null;
    let bestScore = -999;

    this._scratchP0.x = bot.x;
    this._scratchP0.z = bot.z;

    for (let ti = 0; ti < 3; ti++) {
      const tz = st[ti];
      const isCenterHigh = ti === 2;
      this._scratchTarget.x = goalX + ad * 0.6;
      this._scratchTarget.z = tz;

      for (let si = 0; si < SHOT_STRIKES.length; si++) {
        const hx = SHOT_STRIKES[si][0];
        const hy = isCenterHigh ? -0.66 : SHOT_STRIKES[si][1];
        if (isCenterHigh && si > 0) continue; // Single clean center-high chip check

        const plan = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'shoot', pitch, hx, hy);
        if (!plan) continue;
        const isChip = hy <= -0.5;

        // Base realistic-range score
        let s = 54 + clamp((maxShotDist - forwardDistToGoal) / Math.max(1, maxShotDist), 0, 1) * 14;
        if (goalAngleDeg < 22) s -= 50;
        else s += clamp((goalAngleDeg - 22) * 0.35, 0, 10);

        if (onCooldown) s -= 55;

        // GK point-blank / direct chest obstruction penalty (-65 low/driven, -45 chip smother risk)
        let gkBlocked = false;
        let gkChipPenalty = false;
        if (gkPointBlank) {
          if (isChip) {
            gkChipPenalty = true;
          } else {
            gkBlocked = true;
          }
        } else if (!isChip && oppGk && distToGk < 3.8 && minDistToCurve(plan, oppGk.x, oppGk.z, 14) < 1.45) {
          gkBlocked = true;
        }
        if (gkBlocked) s -= 65;
        else if (gkChipPenalty) s -= 45;

        // Outfield defender corridor obstruction (-60)
        let defBlocked = false;
        for (let oi = 0; oi < opps.length; oi++) {
          const opp = opps[oi];
          const dCurve = minDistToCurve(plan, opp.x, opp.z, 14);
          const dBot = dist2D(bot.x, bot.z, opp.x, opp.z);
          if ((!isChip && dCurve < 1.65) || (isChip && dBot < 2.4 && dCurve < 1.4)) {
            defBlocked = true;
            break;
          }
        }
        if (defBlocked) s -= 60;

        // Open/far corner away from GK (+28 to +34) & one-touch finish bonus (+15)
        const gkSep = oppGk ? Math.abs(tz - oppGk.z) : 1.8;
        if (!gkBlocked && !gkChipPenalty && !defBlocked && gkSep >= 1.55) {
          s += 28 + Math.min(6, (gkSep - 1.55) * 3.2);
        } else if (!gkBlocked && !gkChipPenalty && !defBlocked && gkSep >= 1.0) {
          s += 10;
        }
        if (isOneTouch && !gkBlocked && !gkChipPenalty && !defBlocked) s += 15;
        if (hy > 0.3) s += 2;

        s = clamp(s, 0, 100);
        if (s > bestScore) {
          bestScore = s;
          bestPlan = plan;
        }
      }
    }

    return { score: bestPlan ? bestScore : 0, plan: bestPlan };
  }

  _evaluateMateShotOpenness(tx, tz, goalX, goalHalfW, oppGk, opps, pitch) {
    const angleDeg = computeGoalAngleDeg(tx, tz, goalX, goalHalfW);
    if (angleDeg < 22.0) return false;
    const gkSep = oppGk ? Math.abs(tz - oppGk.z) : goalHalfW;
    if (gkSep < 1.5) return false;
    const farZ = oppGk && oppGk.z > 0 ? -goalHalfW * 0.72 : goalHalfW * 0.72;
    this._scratchAlt.x = tx;
    this._scratchAlt.z = tz;
    this._scratchDest.x = goalX;
    this._scratchDest.z = farZ;
    const lanePlan = buildPlanFromAim(this._scratchAlt, this._scratchDest, 'shoot', pitch, 0, 0);
    if (!lanePlan) return false;
    for (let i = 0; i < opps.length; i++) {
      if (minDistToCurve(lanePlan, opps[i].x, opps[i].z, 12) < 1.35) return false;
    }
    return true;
  }

  _scorePass(sim, bot, ctx, goalAngleDeg, gkPointBlank, frontDefenders, nearestOpp) {
    const pitch = sim.pitch;
    const ad = ctx.attackDir;
    const goalX = ctx.oppGoalX;
    const oppGk = ctx.oppGk;
    const opps = ctx.oppOutfield;
    const mates = ctx.teamOutfield;
    const isWide = Math.abs(bot.z) >= pitch.goalHalfW * 0.72;

    let bestPlan = null;
    let bestScore = -999;
    let bestSafeGroundScore = 0;
    let bestMate = null;

    this._scratchP0.x = bot.x;
    this._scratchP0.z = bot.z;

    for (let mi = 0; mi < mates.length; mi++) {
      const mate = mates[mi];
      if (mate.id === bot.id) continue;

      const isFtsReady = Boolean(mate.plan && mate.plan.action === 'first_time_shot');
      const hasMovePlan = Boolean(mate.plan && mate.plan.p2 && !isFtsReady);
      let runDist = 0;
      let vPlayer = PHYSICS.PLAYER_RUN_SPEED * 0.85;
      let fracs;
      if (isFtsReady) {
        fracs = this._scratchFracsFts;
      } else if (hasMovePlan) {
        runDist = dist2D(mate.x, mate.z, mate.plan.p2.x, mate.plan.p2.z);
        const baseSpd = mate.plan.action === 'dribble' ? PHYSICS.PLAYER_DRIBBLE_SPEED : PHYSICS.PLAYER_RUN_SPEED;
        const idealSpd = runDist / Math.max(0.85, TIMINGS.EXEC_DURATION * 0.68);
        vPlayer = clamp(Math.max(baseSpd * 0.72, idealSpd), baseSpd * 0.55, baseSpd * 1.48);
        fracs = runDist <= 5.0 ? this._scratchFracsShort : this._scratchFracsLong;
      } else {
        fracs = this._scratchFracsNoPlan;
      }

      let foundUnblockedPrimary = false;
      for (let fi = 0; fi < fracs.length; fi++) {
        const f = fracs[fi];
        const isFallback = hasMovePlan && f < 0.65;
        if (isFallback && foundUnblockedPrimary) continue;

        let rawX, rawZ;
        if (isFtsReady) {
          rawX = mate.x;
          rawZ = mate.z;
        } else if (hasMovePlan) {
          rawX = lerp(mate.x, mate.plan.p2.x, f);
          rawZ = lerp(mate.z, mate.plan.p2.z, f);
        } else {
          const leadT = clamp(dist2D(bot.x, bot.z, mate.x, mate.z) / PHYSICS.PASS_MAX_SPEED, 0.12, 0.45);
          rawX = mate.x + (mate.vx || 0) * leadT;
          rawZ = mate.z + (mate.vz || 0) * leadT;
        }

        const tx = clamp(rawX, -pitch.halfL + 1.8, pitch.halfL - 1.8);
        const tz = clamp(rawZ, -pitch.halfW + 1.5, pitch.halfW - 1.5);
        const passDist = dist2D(bot.x, bot.z, tx, tz);
        if (passDist < 2.2 || passDist > PHYSICS.MAX_PASS_RANGE * 0.94) continue;

        const tPlayer = isFtsReady ? passDist / PHYSICS.PASS_MAX_SPEED : (hasMovePlan ? (f * runDist) / Math.max(2.0, vPlayer) : passDist / PHYSICS.PASS_MAX_SPEED);
        const calibratedSpeed = (isFtsReady || !hasMovePlan)
          ? null
          : clamp((passDist / Math.max(0.28, tPlayer)) / 0.88, 5.0, PHYSICS.PASS_MAX_SPEED);

        const mateOpen = this._evaluateMateShotOpenness(tx, tz, goalX, pitch.goalHalfW, oppGk, opps, pitch);
        const progress = (tx - bot.x) * ad;
        const cutbackContext = gkPointBlank || isWide || frontDefenders >= 1 || goalAngleDeg < 26 || isFtsReady;
        let mateOppClear = 99;
        for (let oi = 0; oi < opps.length; oi++) {
          const oc = dist2D(tx, tz, opps[oi].x, opps[oi].z);
          if (oc < mateOppClear) mateOppClear = oc;
        }

        this._scratchTarget.x = tx;
        this._scratchTarget.z = tz;

        for (let si = 0; si < PASS_STRIKES.length; si++) {
          const hx = PASS_STRIKES[si][0];
          const hy = PASS_STRIKES[si][1];
          const isChip = hy <= -0.5;
          const plan = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'pass', pitch, hx, hy, calibratedSpeed);
          if (!plan) continue;

          let laneClear = 99;
          let blocked = false;
          for (let oi = 0; oi < opps.length; oi++) {
            const opp = opps[oi];
            const dCurve = minDistToCurve(plan, opp.x, opp.z, 14);
            if (!isChip) {
              if (dCurve < laneClear) laneClear = dCurve;
              if (dCurve < 1.75) blocked = true;
            } else {
              if (dist2D(bot.x, bot.z, opp.x, opp.z) < 1.65 || dist2D(tx, tz, opp.x, opp.z) < 1.55) {
                blocked = true;
              } else {
                laneClear = Math.min(laneClear, 3.0);
              }
            }
          }
          if (!blocked && !isFallback) foundUnblockedPrimary = true;

          let s = 42;
          if (blocked) {
            s -= 58;
          } else if (laneClear >= 2.5) {
            s += 18;
          } else {
            s += clamp((laneClear - 1.75) / 0.75, 0, 1) * 14;
          }

          // Cutback / Open-Goal Bonus (+40)
          if (!blocked && mateOpen && cutbackContext) {
            s += 40;
          } else if (!blocked && isFtsReady) {
            s += 14;
          }

          // Human teammate prime target bonus when open
          if (!blocked && !mate.isBot && mateOppClear >= 2.1) {
            s += tx * ad > -1.0 ? 16 : 12;
          }

          // Progression & pressure relief
          s += clamp(progress * 1.4, -10, 14);
          if (nearestOpp < 3.8) s += 18;
          else if (nearestOpp < 5.2) s += 10;

          if (isFallback) s -= 8;
          if (!blocked && !isChip) {
            const clampedGround = clamp(s, 0, 100);
            if (clampedGround > bestSafeGroundScore) bestSafeGroundScore = clampedGround;
          }

          s = clamp(s, 0, 100);
          if (s > bestScore) {
            bestScore = s;
            bestPlan = plan;
            bestMate = mate;
          }
        }
      }
    }

    return { score: bestPlan ? bestScore : 0, plan: bestPlan, bestSafeGroundScore, targetMate: bestMate };
  }

  _scoreDribble(sim, bot, ctx, forwardDistToGoal, gkPointBlank, nearestOpp) {
    const pitch = sim.pitch;
    const ad = ctx.attackDir;
    const oppGk = ctx.oppGk;
    const opps = ctx.oppOutfield;
    const maxShotDist = Math.min(PHYSICS.MAX_SHOT_RANGE * 0.78, ctx.pitchLen * 0.36);
    const stepLen = PHYSICS.MAX_DRIBBLE_DIST * 0.88;
    const padX = pitch.halfL - 1.8;
    const padZ = pitch.halfW - 1.4;

    const baseAngle = gkPointBlank && oppGk
      ? Math.atan2(bot.z >= oppGk.z ? 1 : -1, -ad * 0.35)
      : (ad > 0 ? 0 : Math.PI);

    this._scratchP0.x = bot.x;
    this._scratchP0.z = bot.z;

    let bestPlan = null;
    let bestScore = -999;

    for (let i = 0; i < DRIBBLE_ANGLES.length; i++) {
      const ang = baseAngle + DRIBBLE_ANGLES[i];
      const tx = clamp(bot.x + Math.cos(ang) * stepLen, -padX, padX);
      const tz = clamp(bot.z + Math.sin(ang) * stepLen, -padZ, padZ);
      this._scratchTarget.x = tx;
      this._scratchTarget.z = tz;
      const plan = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'dribble', pitch, 0, 0);
      if (!plan) continue;

      let minClear = 99;
      for (let oi = 0; oi < opps.length; oi++) {
        const opp = opps[oi];
        const dc = minDistToSegment(bot.x, bot.z, tx, tz, opp.x, opp.z);
        if (dc < minClear) minClear = dc;
      }

      let s = 44;
      if (minClear < 1.55) s -= 38;
      else s += clamp((minClear - 1.55) / 3.4, 0, 1) * 26;

      // Open space carry bonus outside shooting range
      if (forwardDistToGoal > maxShotDist && minClear >= 2.2) s += 16;
      const progress = (tx - bot.x) * ad;
      s += clamp(progress * 2.5, -8, 14);

      // Corner-trap & tight sideline penalty
      const nearEndWall = Math.abs(tx) > pitch.halfL - 3.0;
      const nearSideWall = Math.abs(tz) > pitch.halfW - 2.3;
      if (nearEndWall && nearSideWall) s -= 22;
      else if (nearSideWall) s -= 8;

      if (nearestOpp < 3.2) s -= 14;
      s = clamp(s, 0, 100);

      if (s > bestScore) {
        bestScore = s;
        bestPlan = plan;
      }
    }

    return { score: bestPlan ? bestScore : 0, plan: bestPlan };
  }

  _scoreClearance(sim, bot, ctx, ownGoalX, frontDefenders, nearestOpp, bestSafeGroundScore) {
    const ad = ctx.attackDir;
    const pitch = sim.pitch;
    const distFromOwnGoal = (bot.x - ownGoalX) * ad;

    // Defensive emergency ONLY: trapped inside own defensive third under heavy pressure with no safe ground pass
    if (distFromOwnGoal >= ctx.pitchLen * 0.27) return { score: 0, plan: null };
    if (nearestOpp >= 3.4 && frontDefenders === 0) return { score: 0, plan: null };
    if (bestSafeGroundScore >= 48) return { score: 0, plan: null };

    const wideSign = bot.z >= 0 ? 1 : -1;
    this._scratchP0.x = bot.x;
    this._scratchP0.z = bot.z;
    this._scratchTarget.x = clamp(bot.x + ad * (PHYSICS.MAX_PASS_RANGE * 0.9), -pitch.halfL + 1.8, pitch.halfL - 1.8);
    this._scratchTarget.z = clamp(wideSign * pitch.halfW * 0.72, -pitch.halfW + 1.5, pitch.halfW - 1.5);
    const plan = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'pass', pitch, 0, -0.82);
    if (!plan) return { score: 0, plan: null };

    const score = clamp(82 + (3.4 - Math.min(3.4, nearestOpp)) * 4 + Math.min(6, frontDefenders * 3), 82, 92);
    return { score, plan };
  }

  _buildBotMovePlan(sim, bot, target, fallbackDirX = 1, fallbackDirZ = 0) {
    const pitch = sim.pitch;
    this._scratchP0.x = bot.x;
    this._scratchP0.z = bot.z;
    const maxD = PHYSICS.MAX_MOVE_DIST * 0.92;
    const minD = PHYSICS.MIN_PLAN_DIST * 1.4;
    const padX = pitch.halfL - PHYSICS.PLAYER_RADIUS - 0.55;
    const padZ = pitch.halfW - PHYSICS.PLAYER_RADIUS - 0.55;

    let dx = (target ? target.x : bot.x) - bot.x;
    let dz = (target ? target.z : bot.z) - bot.z;
    const d = Math.hypot(dx, dz);

    if (d > maxD) {
      const s = maxD / d;
      dx *= s;
      dz *= s;
    }

    this._scratchTarget.x = clamp(bot.x + dx, -padX, padX);
    this._scratchTarget.z = clamp(bot.z + dz, -padZ, padZ);

    let plan = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'move', pitch, 0, 0);
    if (plan) return plan;

    const fLen = Math.hypot(fallbackDirX, fallbackDirZ) || 1;
    const fx = fallbackDirX / fLen;
    const fz = fallbackDirZ / fLen;
    const stepDist = Math.max(minD, 1.45);
    const fallbackDirsX = [fx, -bot.x, -fz, fz];
    const fallbackDirsZ = [fz, -bot.z, fx, -fx];
    for (let i = 0; i < 4; i++) {
      const dl = Math.hypot(fallbackDirsX[i], fallbackDirsZ[i]) || 1;
      this._scratchTarget.x = clamp(bot.x + (fallbackDirsX[i] / dl) * stepDist, -padX, padX);
      this._scratchTarget.z = clamp(bot.z + (fallbackDirsZ[i] / dl) * stepDist, -padZ, padZ);
      plan = buildPlanFromAim(this._scratchP0, this._scratchTarget, 'move', pitch, 0, 0);
      if (plan) return plan;
    }
    return null;
  }
}
