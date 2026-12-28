// Deterministic simultaneous turn-based football simulation + intelligent AI bots
import {
  ARENA_END_FENCES,
  BOT_NAMES,
  PHYSICS,
  RULES,
  TIMINGS,
  canUseFirstTimeShot,
  getPitchConfig,
  isInOpponentPenaltyBox,
  sanitizeArenaId,
} from './constants.js?v=20261228_fence_height_bounds';
import {
  buildArcLengthTable,
  buildPlanFromAim,
  clamp,
  clampCurvePlan,
  computeBallLaunchParams,
  computeGoalAngleDeg,
  dist2D,
  evalGkArc,
  lerp,
  minDistToCurve,
  minDistToSegment,
  resolveCornerBevel,
  round2,
} from './math.js?v=20261228_fence_height_bounds';
import {
  DEFAULT_TEAM_KITS,
  generateBotAppearance,
  sanitizeAppearance,
  sanitizeKitId,
} from './kits.js?v=20261228_fence_height_bounds';
import { OutfieldUtilityAI } from './ai-utility.js?v=20261228_fence_height_bounds';

function getFormations(teamSize, pitch) {
  const halfL = pitch.halfL;
  const halfW = pitch.halfW;
  const outfieldCount = Math.max(1, teamSize - 1);

  // Relative positions for Blue team (attacking +X). Red mirrors X and Z.
  const presets = {
    1: [{ x: -1.2, z: 0 }],
    2: [
      { x: -1.25, z: 0 },
      { x: -halfL * 0.48, z: halfW * 0.34 },
    ],
    3: [
      { x: -1.25, z: 0 },
      { x: -halfL * 0.36, z: -halfW * 0.45 },
      { x: -halfL * 0.56, z: halfW * 0.25 },
    ],
    4: [
      { x: -1.25, z: 0 },
      { x: -halfL * 0.28, z: -halfW * 0.5 },
      { x: -halfL * 0.34, z: halfW * 0.48 },
      { x: -halfL * 0.62, z: 0 },
    ],
  };

  return presets[outfieldCount] || presets[2];
}

export class MatchSimulation {
  constructor(options = {}) {
    this.teamSize = clamp(Math.round(Number(options.teamSize) || 3), RULES.MIN_TEAM_SIZE, RULES.MAX_TEAM_SIZE);
    this.pitch = getPitchConfig(this.teamSize);
    this.arena = sanitizeArenaId(options.arena);
    this.teamKits = {
      blue: sanitizeKitId(options.teamKits?.blue, DEFAULT_TEAM_KITS.blue),
      red: sanitizeKitId(options.teamKits?.red, DEFAULT_TEAM_KITS.red),
    };
    this.humanTeam = options.humanTeam || 'blue';
    this.humanRole = options.humanRole || 'outfield';
    this.humanName = options.humanName || 'YOU';
    this.humanUid = options.humanUid || null;
    this.humanAppearance = options.humanAppearance ? sanitizeAppearance(options.humanAppearance) : null;
    this.slotAssignments = options.slotAssignments || null; // optional { [slotId]: { clientId, name, uid, appearance } }
    this.isClientReplica = Boolean(options.isClientReplica);
    this.humanId = null;

    this.phase = 'plan'; // 'plan' | 'push' | 'goal' | 'halftime' | 'golden_goal_intro' | 'restart_pause' | 'match_end'
    this.phaseTimer = TIMINGS.PLAN_DURATION;
    this.phaseDuration = TIMINGS.PLAN_DURATION;
    this.phaseElapsed = 0;
    this.turnNumber = 1;
    this.matchClockSec = 0;
    this.half = 1;
    this.sidesSwapped = false;
    this.halftimeTriggered = false;
    this.isKnockout = Boolean(options.isKnockout);
    this.realisticRules = Boolean(options.realisticRules || options.arena === 'gercekci');
    this.aiDifficulty = clamp(Number(options.aiDifficulty) || 1.0, 0.75, 1.35);
    this.blueTeamName = options.blueTeamName || null;
    this.redTeamName = options.redTeamName || null;
    this.isGoldenGoal = false;
    this.goldenGoalWon = false;
    this.isKickoffTurn = true;
    this.pendingRestart = null;
    this.lastAutWasFun = false;
    this.lastFunAutTime = -999;
    this.score = { blue: 0, red: 0 };
    this.kickoffTeam = 'blue';
    this.lastScorerTeam = null;
    this.winnerTeam = null;
    this.aiPlannedThisTurn = false;
    this.simTime = 0;
    this.ballHistory = [];
    this.events = [];

    this.players = [];
    this.ball = this._createBall();
    this.aiBrain = new OutfieldUtilityAI(this.pitch);

    this._initPlayers();
    this._setupKickoff(this.kickoffTeam);
  }

  getTeamAttackDir(team) {
    return (team === 'blue' ? 1 : -1) * (this.sidesSwapped ? -1 : 1);
  }

  getTeamDefendSign(team) {
    return -this.getTeamAttackDir(team);
  }

  _createBall() {
    return {
      x: 0,
      y: PHYSICS.BALL_RADIUS,
      z: 0,
      vx: 0,
      vy: 0,
      vz: 0,
      radius: PHYSICS.BALL_RADIUS,
      ownerId: null,
      lastTouchTeam: null,
      lastTouch: null,
      prevTouch: null,
      kickImmunityId: null,
      kickImmunityTimer: 0,
      curveActive: false,
      curveTable: null,
      curveDist: 0,
      curveSpeed: 0,
      curveAction: null,
      dragMult: 1.0,
      backspin: 0.0,
      topspin: 0.0,
      spin: 0,
      outHighEmitted: false,
      loftedPass: false,
      escapeStuck: false,
      escapeBaseY: 0,
      trail: [],
    };
  }

  _initPlayers() {
    this.players = [];
    const teams = ['blue', 'red'];
    const outfieldCount = this.teamSize - 1;

    for (const team of teams) {
      const sign = this.getTeamDefendSign(team);
      const attackDir = this.getTeamAttackDir(team);
      const gkId = `${team}_gk`;
      const gkAssign = this.slotAssignments ? this.slotAssignments[gkId] : null;
      const isHumanGk = this.slotAssignments
        ? Boolean(gkAssign && gkAssign.clientId)
        : team === this.humanTeam && this.humanRole === 'gk';
      const gk = {
        id: gkId,
        team,
        role: 'gk',
        slotIndex: 0,
        clientId: isHumanGk ? (gkAssign ? gkAssign.clientId : 'local') : null,
        uid: isHumanGk ? (gkAssign ? gkAssign.uid || null : this.humanUid) : null,
        name: isHumanGk ? (gkAssign ? gkAssign.name : this.humanName) : `${team === 'blue' ? 'B' : 'R'}-GK`,
        appearance: isHumanGk
          ? sanitizeAppearance(gkAssign ? gkAssign.appearance : this.humanAppearance)
          : generateBotAppearance(team, 0),
        isBot: !isHumanGk,
        x: sign * (this.pitch.halfL - this.pitch.gkInset),
        z: 0,
        vx: 0,
        vz: 0,
        facing: attackDir > 0 ? 0 : Math.PI,
        radius: PHYSICS.GK_RADIUS,
        animPhase: 0,
        kickAnim: 0,
        bumpAnim: 0,
        bumpSlowTimer: 0,
        bumpOffX: 0,
        bumpOffZ: 0,
        stunnedTimer: 0,
        pickupCooldown: 0,
        gkTargetZ: 0,
        gkInputDir: 0,
        gkUseTarget: false,
        gkDiveTimer: 0,
        gkRecoverTimer: 0,
        gkJumpTimer: 0,
        gkHasBall: false,
        gkBallMode: null,
        gkDiveCooldown: 0,
        gkDiveDir: 0,
        gkDiveMode: null,
        bumpCooldown: 0,
        aiShotCooldown: 0,
        plan: null,
        curveTable: null,
        curveDist: 0,
        curveMaxDist: 0,
        curveSpeed: 0,
        curveActive: false,
        ready: true,
      };
      this.players.push(gk);
      if (isHumanGk) this.humanId = gkId;

      for (let i = 0; i < outfieldCount; i++) {
        const slotIdx = i + 1;
        const pid = `${team}_${slotIdx}`;
        const outAssign = this.slotAssignments ? this.slotAssignments[pid] : null;
        const isHumanOut = this.slotAssignments
          ? Boolean(outAssign && outAssign.clientId)
          : team === this.humanTeam && this.humanRole === 'outfield' && i === 0;
        const botNameList = BOT_NAMES[team];
        const p = {
          id: pid,
          team,
          role: 'outfield',
          slotIndex: slotIdx,
          clientId: isHumanOut ? (outAssign ? outAssign.clientId : 'local') : null,
          uid: isHumanOut ? (outAssign ? outAssign.uid || null : this.humanUid) : null,
          name: isHumanOut ? (outAssign ? outAssign.name : this.humanName) : botNameList[i % botNameList.length],
          appearance: isHumanOut
            ? sanitizeAppearance(outAssign ? outAssign.appearance : this.humanAppearance)
            : generateBotAppearance(team, slotIdx),
          isBot: !isHumanOut,
          x: 0,
          z: 0,
          vx: 0,
          vz: 0,
          facing: attackDir > 0 ? 0 : Math.PI,
          radius: PHYSICS.PLAYER_RADIUS,
          animPhase: Math.random() * Math.PI * 2,
          kickAnim: 0,
          bumpAnim: 0,
          bumpSlowTimer: 0,
          bumpOffX: 0,
          bumpOffZ: 0,
          stunnedTimer: 0,
          pickupCooldown: 0,
          gkTargetZ: 0,
          gkInputDir: 0,
          gkUseTarget: false,
          gkDiveTimer: 0,
          gkRecoverTimer: 0,
          gkJumpTimer: 0,
          gkHasBall: false,
          gkBallMode: null,
          gkDiveCooldown: 0,
          gkDiveDir: 0,
          gkDiveMode: null,
          bumpCooldown: 0,
          aiShotCooldown: 0,
          aiRole: null,
          aiLastAction: null,
          aiActionCommitUntil: 0,
          aiTargetSpotX: 0,
          aiTargetSpotZ: 0,
          aiSpotCommitUntil: 0,
          aiReceivedPassTurn: -1,
          aiLastScores: null,
          plan: null,
          firstTimeShot: null,
          ftsOriginX: 0,
          ftsOriginZ: 0,
          curveTable: null,
          curveDist: 0,
          curveMaxDist: 0,
          curveSpeed: 0,
          curveActive: false,
          ready: false,
        };
        this.players.push(p);
        if (isHumanOut) this.humanId = pid;
      }
    }
  }

  _setupKickoff(kickoffTeam) {
    this.kickoffTeam = kickoffTeam;
    const blueForm = getFormations(this.teamSize, this.pitch);
    const redForm = getFormations(this.teamSize, this.pitch);

    for (const p of this.players) {
      p.vx = 0;
      p.vz = 0;
      p.plan = null;
      p.firstTimeShot = null;
      p.curveTable = null;
      p.curveDist = 0;
      p.curveActive = false;
      p.ready = p.role === 'gk';
      p.stunnedTimer = 0;
      p.pickupCooldown = 0;
      p.kickAnim = 0;
      p.bumpAnim = 0;
      p.bumpSlowTimer = 0;
      p.bumpOffX = 0;
      p.bumpOffZ = 0;
      p.bumpCooldown = 0;
      p.gkDiveTimer = 0;
      p.gkRecoverTimer = 0;
      p.gkJumpTimer = 0;
      p.gkHasBall = false;
      p.gkBallMode = null;
      p.gkDiveCooldown = 0;
      p.gkDiveMode = null;
      p.curveMaxDist = 0;

      const attackDir = this.getTeamAttackDir(p.team);
      const defendSign = this.getTeamDefendSign(p.team);
      if (p.role === 'gk') {
        const arc = evalGkArc(this.pitch, p.team, 0, defendSign);
        p.x = arc.x;
        p.z = 0;
        p.gkTargetZ = 0;
        p.facing = arc.facing;
      } else {
        const form = p.team === 'blue' ? blueForm : redForm;
        const pos = form[p.slotIndex - 1] || { x: -3.5, z: 0 };
        let x = pos.x * attackDir;
        const z = pos.z * attackDir;
        // Shift non-kickoff striker slightly further back so teams don't overlap on Turn 1
        if (p.slotIndex === 1 && p.team !== kickoffTeam) {
          x = (pos.x - 2.6) * attackDir;
        }
        p.x = x;
        p.z = z;
        p.facing = attackDir > 0 ? 0 : Math.PI;
      }
    }

    // Place ball at center and grant kickoff possession to kickoff team's striker #1
    this.ball = this._createBall();
    const striker = this.players.find((p) => p.team === kickoffTeam && p.slotIndex === 1);
    if (striker) {
      const dir = this.getTeamAttackDir(kickoffTeam);
      const hasMates = this.players.some((p) => p.team === kickoffTeam && p.role === 'outfield' && p.id !== striker.id);
      striker.x = -dir * PHYSICS.POSSESSION_OFFSET * 0.65;
      striker.z = 0;
      // Orient kickoff taker slightly back/sideways toward own supporting teammate for realistic Santra!
      striker.facing = hasMates
        ? (dir > 0 ? Math.PI * 0.78 : Math.PI * 0.22)
        : (dir > 0 ? 0 : Math.PI);
      this.ball.ownerId = striker.id;
      this.ball.lastTouch = null;
      this.ball.prevTouch = null;
      this._recordBallTouch(striker);
      this._snapBallToOwner(striker);
    }

    this.isKickoffTurn = true;
    this.pendingRestart = null;
    this.phase = 'plan';
    this.phaseDuration = TIMINGS.PLAN_DURATION;
    this.phaseTimer = TIMINGS.PLAN_DURATION;
    this.phaseElapsed = 0;
    this.aiPlannedThisTurn = false;
    this.ballHistory = [];
    this._recordBallHistory();
    this._emit('phase_plan', { turn: this.turnNumber });
  }

  _recordBallHistory() {
    this.ballHistory.push({
      t: this.simTime,
      x: this.ball.x,
      z: this.ball.z,
      vx: this.ball.vx,
      vz: this.ball.vz,
    });
    const cutoff = this.simTime - 0.6;
    while (this.ballHistory.length > 2 && this.ballHistory[0].t < cutoff) {
      this.ballHistory.shift();
    }
  }

  _getDelayedBall(delaySec) {
    if (this.ballHistory.length === 0) {
      return { x: this.ball.x, z: this.ball.z, vx: this.ball.vx, vz: this.ball.vz };
    }
    const targetT = this.simTime - delaySec;
    for (let i = this.ballHistory.length - 1; i >= 0; i--) {
      if (this.ballHistory[i].t <= targetT) {
        return this.ballHistory[i];
      }
    }
    return this.ballHistory[0];
  }

  _emit(type, data = {}) {
    this.events.push({ type, ...data });
  }

  consumeEvents() {
    if (this.events.length === 0) return [];
    const out = this.events;
    this.events = [];
    return out;
  }

  getPlayer(id) {
    return this.players.find((p) => p.id === id) || null;
  }

  getPlayerByClient(clientId) {
    if (!clientId) return null;
    return this.players.find((p) => p.clientId === clientId) || null;
  }

  releaseClientToBot(clientId) {
    const p = this.getPlayerByClient(clientId);
    if (p) {
      p.clientId = null;
      p.isBot = true;
      p.ready = true;
    }
  }

  setPlayerPlan(playerId, rawPlan) {
    if (this.phase !== 'plan') return null;
    const p = this.getPlayer(playerId);
    if (!p) return null;
    const isCarrier = this.ball.ownerId === p.id;
    // Allow a GK holding the ball (catch/restart/back-pass) to plan a distribution pass or punt!
    if (p.role === 'gk' && !isCarrier) return null;

    const prevPlan = p.plan;
    const prevAction = prevPlan ? prevPlan.action : null;
    if (!rawPlan) {
      p.plan = null;
      if (!this.isClientReplica && !p.isBot && this.aiPlannedThisTurn) {
        this._computeAllBotPlans(p.team, true);
      }
      return null;
    }

    let action = rawPlan.action || (p.role === 'gk' ? 'pass' : 'move');
    if (p.role === 'gk') {
      action = action === 'shoot' ? 'shoot' : 'pass';
    } else if (!isCarrier) {
      if (
        action === 'first_time_shot' &&
        canUseFirstTimeShot(p, {
          pitch: this.pitch,
          players: this.players,
          ball: this.ball,
          sidesSwapped: this.sidesSwapped,
        })
      ) {
        action = 'first_time_shot';
      } else {
        // Off-ball players outside opponent box (or without team advantage) are restricted to move
        action = 'move';
      }
    } else if (action !== 'shoot' && action !== 'pass' && action !== 'dribble') {
      action = 'dribble';
    }

    const isStrike = action === 'shoot' || action === 'first_time_shot' || action === 'pass';
    const clamped = buildPlanFromAim(
      { x: p.x, z: p.z },
      rawPlan.p2,
      action,
      this.pitch,
      isStrike ? (rawPlan.hitX || 0) : 0,
      isStrike ? (rawPlan.hitY || 0) : 0
    );
    p.plan = clamped;
    // Dynamically update teammate bots on the human's team: force immediate refresh when intent switches
    // or a pass target is redirected significantly (> 1.8u) so RECEIVE_PASS locks/switches/releases instantly!
    if (!this.isClientReplica && !p.isBot && this.aiPlannedThisTurn) {
      const passTargetShifted =
        action === 'pass' &&
        prevAction === 'pass' &&
        prevPlan?.p2 &&
        clamped?.p2 &&
        Math.hypot(clamped.p2.x - prevPlan.p2.x, clamped.p2.z - prevPlan.p2.z) > 1.8;
      this._computeAllBotPlans(p.team, prevAction !== action || passTargetShifted);
    }
    return clamped;
  }

  setPlayerReady(playerId, ready = true) {
    if (this.phase !== 'plan') return;
    const p = this.getPlayer(playerId);
    if (!p) return;
    if (p.role === 'gk' && this.ball.ownerId !== p.id) return;
    p.ready = Boolean(ready);
    if (this._allHumanOutfieldReady()) {
      // Refresh bot plans one final time right before launch so human intent & endpoints are respected
      this._computeAllBotPlans(null, true);
      this.aiPlannedThisTurn = true;
      this._startPushPhase();
    }
  }

  setGoalkeeperInput(playerId, input) {
    const gk = this.getPlayer(playerId);
    if (!gk || gk.role !== 'gk') return;
    // Anchor GK cleanly during distribution planning turn
    if (this.phase === 'plan' && this.ball.ownerId === gk.id) return;
    if (input.dir !== undefined) {
      gk.gkInputDir = clamp(Number(input.dir) || 0, -1, 1);
      if (Math.abs(gk.gkInputDir) > 0.01) {
        gk.gkUseTarget = false;
      }
    }
    if (input.targetZ !== undefined && input.targetZ !== null) {
      const arc = evalGkArc(this.pitch, gk.team, input.targetZ, this.getTeamDefendSign(gk.team));
      gk.gkTargetZ = arc.z;
      gk.gkUseTarget = true;
    }
    if (input.dive) {
      this._triggerGkDive(gk, input.diveDir, Boolean(input.wantJump));
    }
  }

  _triggerGkDive(gk, explicitDir, wantJump = false, diveMode = 'normal') {
    if (
      gk.gkDiveCooldown > 0 ||
      gk.gkDiveTimer > 0 ||
      (gk.gkJumpTimer || 0) > 0 ||
      (gk.gkRecoverTimer || 0) > 0
    ) {
      return;
    }
    const noDir = explicitDir === undefined || Math.abs(explicitDir) <= 0.05;
    const ballAirborne = this.ball.y > 1.25 || this.ball.vy > 2.2;
    if (wantJump || (noDir && Math.abs(gk.gkInputDir) <= 0.05 && ballAirborne)) {
      gk.gkJumpTimer = PHYSICS.GK_JUMP_DURATION || 0.44;
      gk.gkDiveTimer = 0;
      gk.gkDiveDir = 0;
      gk.gkDiveMode = 'jump';
      gk.gkRecoverTimer = 0;
      gk.gkDiveCooldown = PHYSICS.GK_DIVE_COOLDOWN;
      gk.gkUseTarget = false;
      this._emit('gk_jump', { team: gk.team, x: gk.x, z: gk.z });
      return;
    }

    let dir = 0;
    if (explicitDir !== undefined && Math.abs(explicitDir) > 0.05) {
      // Player explicitly held A/Left (-1) or D/Right (+1) while pressing Space!
      dir = Math.sign(explicitDir);
    } else if (Math.abs(gk.gkInputDir) > 0.05) {
      dir = Math.sign(gk.gkInputDir);
    } else if (gk.gkUseTarget && Math.abs(gk.gkTargetZ - gk.z) > 0.25) {
      dir = Math.sign(gk.gkTargetZ - gk.z);
    } else if (Math.abs(this.ball.z - gk.z) > 0.35) {
      dir = Math.sign(this.ball.z - gk.z);
    } else {
      // Dead-center ball with no direction held -> quick low spread block!
      dir = 0;
    }
    gk.gkDiveDir = dir;
    gk.gkDiveMode = dir !== 0 ? (diveMode || 'normal') : 'normal';
    gk.gkDiveTimer = PHYSICS.GK_DIVE_DURATION;
    gk.gkRecoverTimer = 0;
    gk.gkDiveCooldown = PHYSICS.GK_DIVE_COOLDOWN;
    gk.gkUseTarget = false;
    this._emit('gk_dive', { team: gk.team, x: gk.x, z: gk.z, dir, mode: gk.gkDiveMode });
  }

  _allHumanOutfieldReady() {
    const humanPlanners = this.players.filter(
      (p) => !p.isBot && (p.role === 'outfield' || (p.role === 'gk' && this.ball.ownerId === p.id))
    );
    return humanPlanners.length > 0 && humanPlanners.every((p) => p.ready);
  }

  step(rawDt) {
    const dt = Math.min(rawDt, 0.05);
    const maxSubDt = 1 / 60;
    const steps = Math.max(1, Math.ceil(dt / maxSubDt));
    const subDt = dt / steps;
    for (let i = 0; i < steps; i++) {
      this._subStep(subDt);
    }
  }

  _subStep(dt) {
    this.simTime += dt;
    this.phaseElapsed += dt;
    this._recordBallHistory();

    // Timers on players
    for (const p of this.players) {
      if (p.kickAnim > 0) p.kickAnim = Math.max(0, p.kickAnim - dt * 3.8);
      if (p.bumpAnim > 0) p.bumpAnim = Math.max(0, p.bumpAnim - dt * 4.5);
      if (p.bumpSlowTimer > 0) p.bumpSlowTimer = Math.max(0, p.bumpSlowTimer - dt);
      if (p.bumpCooldown > 0) p.bumpCooldown = Math.max(0, p.bumpCooldown - dt);
      if (p.gkJumpTimer > 0) p.gkJumpTimer = Math.max(0, p.gkJumpTimer - dt);
      if (p.bumpOffX || p.bumpOffZ) {
        const bDecay = Math.exp(-5.5 * dt);
        p.bumpOffX *= bDecay;
        p.bumpOffZ *= bDecay;
        if (Math.hypot(p.bumpOffX, p.bumpOffZ) < 0.01) {
          p.bumpOffX = 0;
          p.bumpOffZ = 0;
        }
      }
      if (p.stunnedTimer > 0) p.stunnedTimer = Math.max(0, p.stunnedTimer - dt);
      if (p.pickupCooldown > 0) p.pickupCooldown = Math.max(0, p.pickupCooldown - dt);
      if (p.gkDiveCooldown > 0) p.gkDiveCooldown = Math.max(0, p.gkDiveCooldown - dt);
    }
    if (this.ball.kickImmunityTimer > 0) {
      this.ball.kickImmunityTimer = Math.max(0, this.ball.kickImmunityTimer - dt);
      if (this.ball.kickImmunityTimer === 0) this.ball.kickImmunityId = null;
    }

    // Advance 90-minute football clock (180 real seconds = 90') during active play
    if (this.phase === 'plan' || this.phase === 'push') {
      if (!this.isGoldenGoal) {
        this.matchClockSec = Math.min(TIMINGS.MATCH_REAL_DURATION, this.matchClockSec + dt);
      }
      this._updateGoalkeepers(dt);
    }

    if (!this.isClientReplica && !this.isGoldenGoal && (this.phase === 'plan' || this.phase === 'push')) {
      if (this.matchClockSec >= TIMINGS.MATCH_REAL_DURATION) {
        this._finishMatch();
        return;
      }
      if (!this.halftimeTriggered && this.matchClockSec >= TIMINGS.HALFTIME_REAL_SEC) {
        this._triggerHalftime();
        return;
      }
    }

    if (this.phase === 'plan') {
      this.phaseTimer = Math.max(0, this.phaseTimer - dt);
      if (!this.isClientReplica) {
        // AI bots show their planned arrows slightly after PLAN begins, then refresh on throttled 6-8 Hz Utility AI cadence
        if (!this.aiPlannedThisTurn && this.phaseElapsed >= TIMINGS.AI_PLAN_DELAY) {
          this._computeAllBotPlans(null, true);
          this.aiPlannedThisTurn = true;
        } else if (this.aiPlannedThisTurn && this.phaseTimer > 0.05) {
          this._computeAllBotPlans(null, false);
        }
        if (this.phaseTimer <= 0) {
          this._computeAllBotPlans(null, true);
          this.aiPlannedThisTurn = true;
          this._startPushPhase();
        }
      }
    } else if (this.phase === 'push') {
      this.phaseTimer = Math.max(0, this.phaseTimer - dt);
      this._updatePushPhysics(dt);
      if (!this.isClientReplica && this.phase === 'push') {
        const allDone = this.players.every((p) => !p.curveActive);
        const ballSpeed = Math.hypot(this.ball.vx, this.ball.vz);
        if (
          this.phaseTimer <= 0 ||
          (this.phaseElapsed >= TIMINGS.SETTLE_MIN_TIME && allDone && !this.ball.curveActive && ballSpeed < 0.55)
        ) {
          this._startPlanPhase();
        }
      }
    } else if (this.phase === 'goal') {
      this.phaseTimer = Math.max(0, this.phaseTimer - dt);
      this._updateGoalCelebrationBall(dt);
      if (!this.isClientReplica && this.phaseTimer <= 0) {
        if (this.isGoldenGoal && this.goldenGoalWon) {
          this._finishMatch();
        } else if (!this.isGoldenGoal && this.matchClockSec >= TIMINGS.MATCH_REAL_DURATION) {
          this._finishMatch();
        } else if (!this.isGoldenGoal && !this.halftimeTriggered && this.matchClockSec >= TIMINGS.HALFTIME_REAL_SEC) {
          this._triggerHalftime();
        } else {
          const nextKickoff = this.lastScorerTeam === 'blue' ? 'red' : 'blue';
          this.turnNumber += 1;
          this._setupKickoff(nextKickoff);
        }
      }
    } else if (this.phase === 'halftime') {
      this.phaseTimer = Math.max(0, this.phaseTimer - dt);
      if (!this.isClientReplica && this.phaseTimer <= 0) {
        this.turnNumber += 1;
        this._setupKickoff('red');
      }
    } else if (this.phase === 'golden_goal_intro') {
      this.phaseTimer = Math.max(0, this.phaseTimer - dt);
      if (!this.isClientReplica && this.phaseTimer <= 0) {
        this.turnNumber += 1;
        this._setupKickoff('blue');
      }
    } else if (this.phase === 'restart_pause') {
      this.phaseTimer = Math.max(0, this.phaseTimer - dt);
      if ((this.arena === 'sokak' || this.arena === 'orman') && !this.realisticRules) {
        this._updateEscapeBall(dt);
      }
      if (!this.isClientReplica && this.phaseTimer <= 0) {
        this._applyPendingRestart();
      }
    }
  }

  _updateEscapeBall(dt) {
    const b = this.ball;
    const r = PHYSICS.BALL_RADIUS;
    const halfL = this.pitch.halfL;
    const halfW = this.pitch.halfW;
    const funEvent = this.pendingRestart ? this.pendingRestart.funEvent : null;

    if (b.escapeStuck) {
      // Gentle leaf-sway oscillation while lodged in Orman tree canopy
      b.vx = 0;
      b.vz = 0;
      b.vy = 0;
      b.y = b.escapeBaseY + Math.sin(this.simTime * 6.5) * 0.08;
      return;
    }

    b.x += b.vx * dt;
    b.z += b.vz * dt;
    b.vy -= PHYSICS.GRAVITY * dt;
    b.y += b.vy * dt;

    if (b.y <= r) {
      b.y = r;
      if (b.vy < -1.8) {
        b.vy = -b.vy * 0.45;
        b.vx *= 0.84;
        b.vz *= 0.84;
      } else {
        b.vy = 0;
        const drag = Math.exp(-1.7 * dt);
        b.vx *= drag;
        b.vz *= drag;
      }
    } else {
      const airDrag = Math.exp(-0.42 * dt);
      b.vx *= airDrag;
      b.vz *= airDrag;
    }

    if (funEvent === 'tree_stuck' && this.arena === 'orman') {
      if ((Math.abs(b.x) > halfL + 4.2 || Math.abs(b.z) > halfW + 3.8) && b.y >= 2.0) {
        b.escapeStuck = true;
        b.escapeBaseY = clamp(b.y, 3.4, 5.2);
        b.y = b.escapeBaseY;
        b.vx *= 0.08;
        b.vz *= 0.08;
        b.vy = 0;
        return;
      }
    } else if (funEvent === 'window_break' && this.arena === 'sokak') {
      if (Math.abs(b.x) > halfL + 7.2) {
        b.x = Math.sign(b.x) * (halfL + 7.2);
        b.vx = -b.vx * 0.35;
        b.vy *= 0.45;
      }
      if (Math.abs(b.z) > halfW + 6.2) {
        b.z = Math.sign(b.z) * (halfW + 6.2);
        b.vz = -b.vz * 0.35;
        b.vy *= 0.45;
      }
    }

    // Outer safety bounds so escaped ball stays visible inside the surrounding map
    const maxX = halfL + 14;
    const maxZ = halfW + 11;
    if (Math.abs(b.x) > maxX) {
      b.x = Math.sign(b.x) * maxX;
      b.vx = -b.vx * 0.25;
    }
    if (Math.abs(b.z) > maxZ) {
      b.z = Math.sign(b.z) * maxZ;
      b.vz = -b.vz * 0.25;
    }
  }

  _scheduleRestart(info) {
    if (this.isClientReplica || this.phase !== 'push') return;
    const isEscapeArena = (this.arena === 'sokak' || this.arena === 'orman') && !this.realisticRules;
    const exitY = info.exitY !== undefined ? info.exitY : this.ball.y;
    const highThreshold = PHYSICS.HIGH_AUT_HEIGHT_THRESHOLD || 4.0;
    const isGoalLineHighAut =
      isEscapeArena &&
      info.kind === 'out' &&
      info.source === 'goal_line' &&
      exitY >= highThreshold;
    let funEvent = null;
    if (info.kind === 'out') {
      const cooldownReady = !this.lastAutWasFun && (this.simTime - this.lastFunAutTime) >= 25.0;
      if (isGoalLineHighAut && cooldownReady && Math.random() < 0.3) {
        funEvent = this.arena === 'orman' ? 'tree_stuck' : 'window_break';
        this.lastAutWasFun = true;
        this.lastFunAutTime = this.simTime;
      } else {
        this.lastAutWasFun = false;
      }
    }
    const dur = funEvent
      ? (TIMINGS.FUN_AUT_BANNER_DURATION || 1.85)
      : isEscapeArena
        ? (TIMINGS.ESCAPE_RESTART_DURATION || 1.65)
        : (TIMINGS.RESTART_BANNER_DURATION || 1.05);

    this.pendingRestart = { ...info, funEvent };
    this.phase = 'restart_pause';
    this.phaseDuration = dur;
    this.phaseTimer = dur;
    this.phaseElapsed = 0;
    this.ball.curveActive = false;
    this.ball.ownerId = null;
    this.ball.escapeStuck = false;
    this.ball.escapeBaseY = 0;
    if (!isEscapeArena) {
      this.ball.vx = 0;
      this.ball.vz = 0;
      this.ball.vy = 0;
      this.ball.trail = [];
    }
    for (const p of this.players) {
      p.curveActive = false;
      p.vx = 0;
      p.vz = 0;
      p.plan = null;
    }
    this._emit('restart_banner', {
      kind: info.kind,
      team: info.team,
      funEvent,
      x: this.ball.x,
      z: this.ball.z,
    });
  }

  _applyPendingRestart() {
    const info = this.pendingRestart;
    this.pendingRestart = null;
    if (!info) {
      this._startPlanPhase();
      return;
    }
    const team = info.team === 'red' ? 'red' : 'blue';
    const oppTeam = team === 'blue' ? 'red' : 'blue';

    for (const p of this.players) {
      p.vx = 0;
      p.vz = 0;
      p.plan = null;
      p.firstTimeShot = null;
      p.curveActive = false;
      p.curveTable = null;
      p.curveDist = 0;
      p.gkHasBall = false;
      p.gkBallMode = null;
      p.gkDiveTimer = 0;
      p.gkJumpTimer = 0;
      p.gkRecoverTimer = 0;
      p.gkDiveMode = null;
      p.bumpOffX = 0;
      p.bumpOffZ = 0;
      p.bumpSlowTimer = 0;
      p.ready = p.role === 'gk';
    }

    if (info.mode === 'gk') {
      const gk = this.players.find((p) => p.team === team && p.role === 'gk');
      if (gk) {
        const defendSign = this.getTeamDefendSign(team);
        const arc = evalGkArc(this.pitch, team, 0, defendSign);
        gk.x = arc.x;
        gk.z = 0;
        gk.facing = arc.facing;
        gk.gkHasBall = true;
        gk.gkBallMode = this.realisticRules && info.kind === 'out' ? 'feet' : 'hands';
        gk.ready = false;
        this.ball.ownerId = gk.id;
        this._recordBallTouch(gk);
        this._snapBallToOwner(gk);

        // Gently nudge ONLY opposing players inside restarting GK's penalty box just outside
        const boxDepth = this.pitch.penaltyL + 1.35;
        for (const op of this.players) {
          if (op.team !== oppTeam || op.role !== 'outfield') continue;
          const inBoxX = defendSign < 0
            ? op.x < -this.pitch.halfL + boxDepth
            : op.x > this.pitch.halfL - boxDepth;
          const inBoxZ = Math.abs(op.z) <= this.pitch.penaltyW + 0.6;
          if (inBoxX && inBoxZ) {
            op.x = defendSign < 0 ? -this.pitch.halfL + boxDepth : this.pitch.halfL - boxDepth;
          }
        }
      }
    } else if (info.kind === 'throw_in') {
      const sz = info.exitZ >= 0 ? 1 : -1;
      const sx = clamp(info.exitX || 0, -this.pitch.halfL + 1.2, this.pitch.halfL - 1.2);
      const spotZ = sz * (this.pitch.halfW - 0.55);
      const takers = this.players.filter((p) => p.team === team && p.role === 'outfield');
      takers.sort((a, b) => dist2D(a.x, a.z, sx, spotZ) - dist2D(b.x, b.z, sx, spotZ));
      const taker = takers[0];
      if (taker) {
        taker.x = sx;
        taker.z = spotZ;
        taker.facing = sz > 0 ? -Math.PI / 2 : Math.PI / 2;
        this.ball.ownerId = taker.id;
        this._recordBallTouch(taker);
        this._snapBallToOwner(taker);
        // Push opponents safely back from throw-in spot
        for (const op of this.players) {
          if (op.team !== oppTeam || op.role !== 'outfield') continue;
          const dx = op.x - sx;
          const dz = op.z - spotZ;
          const d = Math.hypot(dx, dz);
          if (d < 3.8) {
            const nx = d > 1e-4 ? dx / d : 0;
            const nz = d > 1e-4 ? dz / d : -sz;
            op.x = clamp(sx + nx * 3.8, -this.pitch.halfL + 1.0, this.pitch.halfL - 1.0);
            op.z = clamp(spotZ + nz * 3.8, -this.pitch.halfW + 1.0, this.pitch.halfW - 1.0);
          }
        }
      }
    } else if (info.kind === 'corner' && info.mode === 'corner_arc') {
      const signX = info.exitX >= 0 ? 1 : -1;
      const signZ = info.exitZ >= 0 ? 1 : -1;
      const cx = signX * (this.pitch.halfL - 0.65);
      const cz = signZ * (this.pitch.halfW - 0.65);
      const takers = this.players.filter((p) => p.team === team && p.role === 'outfield');
      takers.sort((a, b) => dist2D(a.x, a.z, cx, cz) - dist2D(b.x, b.z, cx, cz));
      const taker = takers[0];
      if (taker) {
        taker.x = cx;
        taker.z = cz;
        taker.facing = Math.atan2(-signZ, -signX * 0.5);
        this.ball.ownerId = taker.id;
        this._recordBallTouch(taker);
        this._snapBallToOwner(taker);
        // Push defenders outside corner baraj radius (4.5 units)
        for (const op of this.players) {
          if (op.team !== oppTeam || op.role !== 'outfield') continue;
          const dx = op.x - cx;
          const dz = op.z - cz;
          const d = Math.hypot(dx, dz);
          if (d < 4.5) {
            const nx = d > 1e-4 ? dx / d : -signX * Math.SQRT1_2;
            const nz = d > 1e-4 ? dz / d : -signZ * Math.SQRT1_2;
            op.x = clamp(cx + nx * 4.5, -this.pitch.halfL + 1.0, this.pitch.halfL - 1.0);
            op.z = clamp(cz + nz * 4.5, -this.pitch.halfW + 1.0, this.pitch.halfW - 1.0);
          }
        }
      }
    }

    this.ball.curveActive = false;
    this.ball.trail = [];
    this.phase = 'plan';
    this.phaseDuration = TIMINGS.PLAN_DURATION;
    this.phaseTimer = TIMINGS.PLAN_DURATION;
    this.phaseElapsed = 0;
    this.turnNumber += 1;
    this.aiPlannedThisTurn = false;
    this._emit('phase_plan', { turn: this.turnNumber });
  }

  _startGoldenGoal() {
    this.isGoldenGoal = true;
    this.goldenGoalWon = false;
    this.matchClockSec = TIMINGS.MATCH_REAL_DURATION;
    this.phase = 'golden_goal_intro';
    this.phaseDuration = TIMINGS.GOLDEN_GOAL_BANNER_DURATION || 2.4;
    this.phaseTimer = TIMINGS.GOLDEN_GOAL_BANNER_DURATION || 2.4;
    this.phaseElapsed = 0;
    for (const p of this.players) {
      p.plan = null;
      p.firstTimeShot = null;
      p.curveActive = false;
      p.curveTable = null;
      p.curveDist = 0;
      p.vx = 0;
      p.vz = 0;
    }
    this.ball.curveActive = false;
    this.ball.ownerId = null;
    this.ball.vx = 0;
    this.ball.vz = 0;
    this.ball.vy = 0;
    this.ball.trail = [];
    this._emit('golden_goal_start', {});
  }

  _triggerHalftime() {
    this.halftimeTriggered = true;
    this.half = 2;
    this.sidesSwapped = true;
    this.matchClockSec = TIMINGS.HALFTIME_REAL_SEC;
    this.phase = 'halftime';
    this.phaseDuration = TIMINGS.HALFTIME_BANNER_DURATION;
    this.phaseTimer = TIMINGS.HALFTIME_BANNER_DURATION;
    this.phaseElapsed = 0;
    for (const p of this.players) {
      p.plan = null;
      p.firstTimeShot = null;
      p.curveActive = false;
      p.curveTable = null;
      p.curveDist = 0;
      p.vx = 0;
      p.vz = 0;
      p.bumpOffX = 0;
      p.bumpOffZ = 0;
      p.bumpSlowTimer = 0;
    }
    this.ball.curveActive = false;
    this.ball.ownerId = null;
    this.ball.vx = 0;
    this.ball.vz = 0;
    this.ball.vy = 0;
    this.ball.trail = [];
    this._emit('halftime', { half: 2, sidesSwapped: true });
  }

  _finishMatch() {
    // Knockout tiebreaker: tied at 90' -> Golden Goal sudden-death overtime (no draws!)
    if (this.isKnockout && this.score.blue === this.score.red && !this.isGoldenGoal) {
      this._startGoldenGoal();
      return;
    }
    this.matchClockSec = TIMINGS.MATCH_REAL_DURATION;
    this.phase = 'match_end';
    this.phaseTimer = 0;
    this.winnerTeam =
      this.score.blue > this.score.red
        ? 'blue'
        : this.score.red > this.score.blue
          ? 'red'
          : 'draw';
    this.ball.curveActive = false;
    this.ball.ownerId = null;
    this.ball.vx = 0;
    this.ball.vz = 0;
    for (const p of this.players) {
      p.plan = null;
      p.firstTimeShot = null;
      p.curveActive = false;
      p.vx = 0;
      p.vz = 0;
    }
    this._emit('match_end', {
      winner: this.winnerTeam,
      score: { ...this.score },
      goldenGoal: this.goldenGoalWon,
    });
  }

  _startPlanPhase() {
    this.phase = 'plan';
    this.phaseDuration = TIMINGS.PLAN_DURATION;
    this.phaseTimer = TIMINGS.PLAN_DURATION;
    this.phaseElapsed = 0;
    this.turnNumber += 1;
    this.aiPlannedThisTurn = false;

    for (const p of this.players) {
      p.plan = null;
      p.firstTimeShot = null;
      p.curveActive = false;
      p.curveTable = null;
      p.curveDist = 0;
      p.ready = p.role === 'gk';
      p.vx *= 0.25;
      p.vz *= 0.25;
      if (p.aiShotCooldown > 0) p.aiShotCooldown -= 1;
    }
    // Keep ball momentum gently damped into next planning phase across all arenas.
    if (!this.ball.ownerId) {
      this.ball.vx *= 0.45;
      this.ball.vz *= 0.45;
      if (Math.hypot(this.ball.vx, this.ball.vz) < 0.4) {
        this.ball.vx = 0;
        this.ball.vz = 0;
      }
    }
    this.ball.curveActive = false;
    this.ball.loftedPass = false;
    this.ball.trail = [];
    this._emit('phase_plan', { turn: this.turnNumber });
  }

  _startPushPhase() {
    this.phase = 'push';
    this.phaseDuration = TIMINGS.EXEC_DURATION;
    this.phaseTimer = TIMINGS.EXEC_DURATION;
    this.phaseElapsed = 0;
    this.isKickoffTurn = false;
    this.ball.trail = [];

    for (const p of this.players) {
      if (!p.plan) continue;
      const isCarrier = this.ball.ownerId === p.id;
      if (p.role === 'gk') {
        if (!isCarrier) {
          p.plan = null;
          continue;
        }
        const gkPlan = clampCurvePlan({ ...p.plan, p0: { x: p.x, z: p.z } }, this.pitch);
        if (gkPlan && (gkPlan.action === 'pass' || gkPlan.action === 'shoot')) {
          this._launchBallCurve(p, gkPlan);
          const tan = buildArcLengthTable(gkPlan.p0, gkPlan.p1, gkPlan.p2, 10).sampleAtDistance(0.1);
          p.facing = Math.atan2(tan.tz, tan.tx);
          p.kickAnim = 1.0;
        }
        p.gkHasBall = false;
        p.gkBallMode = null;
        p.plan = null;
        p.ready = true;
        continue;
      }

      const plan = clampCurvePlan({ ...p.plan, p0: { x: p.x, z: p.z } }, this.pitch);
      if (!plan) continue;

      p.firstTimeShot = null;
      if (isCarrier && (plan.action === 'shoot' || plan.action === 'pass' || plan.action === 'first_time_shot')) {
        const launchPlan = plan.action === 'first_time_shot' ? { ...plan, action: 'shoot' } : plan;
        this._launchBallCurve(p, launchPlan);
        // Subtle follow-through lunge step by the kicker
        const tan = buildArcLengthTable(launchPlan.p0, launchPlan.p1, launchPlan.p2, 10).sampleAtDistance(0.1);
        p.facing = Math.atan2(tan.tz, tan.tx);
        p.vx = tan.tx * 2.5;
        p.vz = tan.tz * 2.5;
        p.kickAnim = 1.0;
        p.plan = null;
      } else if (!isCarrier && plan.action === 'first_time_shot') {
        // Arm Event-Chained One-Touch Shot ("Gelişine Şut") — hold ready stance inside the box!
        p.firstTimeShot = plan;
        p.ftsOriginX = p.x;
        p.ftsOriginZ = p.z;
        p.curveActive = false;
        p.curveTable = null;
        p.curveDist = 0;
        p.curveMaxDist = 0;
        const aimAngle = Math.atan2(plan.p2.z - p.z, plan.p2.x - p.x);
        p.facing = aimAngle;
        p.vx = 0;
        p.vz = 0;
        p.plan = null;
      } else {
        // Movement or Dribble
        const table = buildArcLengthTable(plan.p0, plan.p1, plan.p2, 32);
        p.curveTable = table;
        p.curveDist = 0;
        p.curveMaxDist = table.totalLength;
        p.curveActive = true;
        const baseSpeed = plan.action === 'dribble' ? PHYSICS.PLAYER_DRIBBLE_SPEED : PHYSICS.PLAYER_RUN_SPEED;
        // Scale speed gently so long paths finish within EXEC_DURATION while short paths feel snappy
        const idealSpeed = table.totalLength / Math.max(0.85, TIMINGS.EXEC_DURATION * 0.68);
        p.curveSpeed = clamp(Math.max(baseSpeed * 0.72, idealSpeed), baseSpeed * 0.55, baseSpeed * 1.48);
        p.plan = null;
      }
    }

    this._emit('phase_push', { turn: this.turnNumber });
  }

  _recordBallTouch(player) {
    if (!player) return;
    const prev = this.ball.lastTouch;
    if (prev && prev.team !== player.team) {
      // Opponent intercepted, tackled, saved, or struck the ball: clear previous assist chain!
      this.ball.prevTouch = null;
    } else if (prev && prev.team === player.team && prev.playerId !== player.id) {
      this.ball.prevTouch = prev;
    }
    this.ball.lastTouch = {
      playerId: player.id,
      team: player.team,
      uid: player.uid || null,
      name: player.name || (player.team === 'blue' ? 'Mavi' : 'Kırmızı'),
    };
    this.ball.lastTouchTeam = player.team;
  }

  /**
   * Zero-allocation corridor & proximity threat evaluator for smart ground vs. lofted passes.
   * Returns { speed, vy, lofted: true } when an opposing player presses close to the passer
   * or sits inside the pass corridor; returns null for a crisp ground pass on clear lanes.
   */
  _evaluateSmartPassLoft(passer, plan, tableLength) {
    if (!passer || !plan || !plan.p0 || !plan.p2) return null;
    const ax = plan.p0.x;
    const az = plan.p0.z;
    const bx = plan.p2.x;
    const bz = plan.p2.z;
    const abx = bx - ax;
    const abz = bz - az;
    const abLenSq = abx * abx + abz * abz;
    const distAB = Math.sqrt(abLenSq);
    if (distAB < 2.2) return null;

    const isGkPasser = passer.role === 'gk';
    const pressRadius = isGkPasser ? 3.6 : 2.95;
    const pressLane = isGkPasser ? 2.3 : 2.05;
    let blocked = false;
    let hasOriginPress = false;
    let worstU = 0.5;
    let worstDistFromMid = -1;

    const players = this.players;
    for (let i = 0; i < players.length; i++) {
      const opp = players[i];
      if (opp.team === passer.team) continue;
      const dOrigin = Math.hypot(opp.x - ax, opp.z - az);
      if (opp.role === 'gk' && !(distAB <= 9.5 && dOrigin < 6.0)) continue;

      const t = ((opp.x - ax) * abx + (opp.z - az) * abz) / abLenSq;
      const dLane = minDistToSegment(ax, az, bx, bz, opp.x, opp.z);
      const isOriginPress = dOrigin <= pressRadius && t >= -0.05 && t <= 0.85 && dLane <= pressLane;
      const isLaneBlocker = t >= 0.08 && t <= 0.88 && dLane <= 1.75;
      if (isOriginPress || isLaneBlocker) {
        blocked = true;
        if (isOriginPress) hasOriginPress = true;
        // Account for blocker's front collision edge when pressing near the passer
        const dFront = Math.max(0.85, dOrigin - (opp.radius + PHYSICS.BALL_RADIUS + 0.15));
        const uEff = isOriginPress ? clamp(dFront / Math.max(1, distAB), 0.12, 0.85) : clamp(t, 0.22, 0.78);
        const edgeDist = Math.abs(uEff - 0.5);
        if (edgeDist > worstDistFromMid) {
          worstDistFromMid = edgeDist;
          worstU = uEff;
        }
      }
    }

    if (!blocked) return null;

    const g = PHYSICS.GRAVITY;
    const y0 = PHYSICS.BALL_RADIUS;
    const hClear = PHYSICS.PLAYER_HEIGHT + 0.52;
    const tReq = Math.sqrt((2 * (hClear - y0)) / Math.max(0.12, g * worstU * (1 - worstU)));
    const T = clamp(tReq, hasOriginPress ? 1.04 : 0.78, hasOriginPress ? 1.24 : 1.12);
    const speed = clamp(tableLength / T, hasOriginPress ? 5.2 : 5.8, hasOriginPress ? 10.2 : PHYSICS.PASS_MAX_SPEED);
    const tAct = tableLength / speed;
    const vy = clamp(0.5 * g * tAct, hasOriginPress ? 13.4 : 9.8, 16.2);
    return { speed, vy, lofted: true };
  }

  _launchBallCurve(player, plan, eventType = null) {
    const table = buildArcLengthTable(plan.p0, plan.p1, plan.p2, 36);
    const isShoot = plan.action === 'shoot' || plan.action === 'first_time_shot';
    const lp = computeBallLaunchParams(
      plan.action,
      table.totalLength,
      plan.hitX || 0,
      plan.hitY || 0,
      !isShoot ? (plan.passSpeed || null) : null,
      plan.goalDistFrac !== undefined ? plan.goalDistFrac : null
    );

    let isLoftedPass = false;
    if (!isShoot && plan.action === 'pass') {
      const smartLoft = this._evaluateSmartPassLoft(player, plan, table.totalLength);
      if (smartLoft) {
        if (lp.vy < smartLoft.vy) {
          lp.speed = smartLoft.speed;
          lp.vy = smartLoft.vy;
          lp.backspin = Math.max(lp.backspin, 0.55);
        }
        isLoftedPass = true;
      } else {
        isLoftedPass = lp.vy >= 5.5;
      }
    }

    const startSample = table.sampleAtDistance(0.1);
    if (player.role === 'gk') {
      player.gkHasBall = false;
      player.gkBallMode = null;
    }
    this.ball.ownerId = null;
    this.ball.lastShooterId = isShoot ? player.id : null;
    this._recordBallTouch(player);
    this.ball.kickImmunityId = player.id;
    this.ball.kickImmunityTimer = PHYSICS.KICK_IMMUNITY_TIME;
    this.ball.curveActive = true;
    this.ball.loftedPass = isLoftedPass;
    this.ball.curveTable = table;
    this.ball.curveDist = 0.05;
    this.ball.curveSpeed = lp.speed;
    this.ball.curveAction = isShoot ? 'shoot' : 'pass';
    this.ball.dragMult = lp.dragMult;
    this.ball.backspin = lp.backspin;
    this.ball.topspin = lp.topspin;
    this.ball.vx = startSample.tx * lp.speed;
    this.ball.vz = startSample.tz * lp.speed;
    this.ball.vy = lp.vy;
    this.ball.outHighEmitted = false;
    this.ball.spin = (plan.hitX || 0) * (isShoot ? 18 : 10);

    this._emit(eventType || (isShoot ? 'kick' : 'pass'), {
      team: player.team,
      x: this.ball.x,
      z: this.ball.z,
      power: lp.powerFrac,
      curved: Math.abs(plan.hitX || 0) > 0.12,
      chipped: Boolean((plan.hitY || 0) < -0.2 || isLoftedPass),
    });
  }

  _updateGoalkeepers(dt) {
    for (const gk of this.players) {
      if (gk.role !== 'gk') continue;
      // Anchor GK calmly during distribution planning turn (hands or back-pass feet)
      if (this.phase === 'plan' && this.ball.ownerId === gk.id) {
        gk.vx = 0;
        gk.vz = 0;
        continue;
      }
      const defendSign = this.getTeamDefendSign(gk.team);
      const curArc = evalGkArc(this.pitch, gk.team, gk.z, defendSign);
      const maxZ = curArc.maxZ;
      gk.x = curArc.x;
      gk.facing = curArc.facing;

      // Two-Phase AI GK reaction (time-to-intercept physics):
      // Phase 1 (far/early): stay on feet and sprint laterally to reach predicted crossing Z ahead of the ball.
      // Phase 2 (close window): decisive vertical jump (with subtle lateral drift) or angled reach dive.
      gk._aiTrackingShot = false;
      gk._aiShotLongFactor = 0;
      if (gk.isBot) {
        const oppScale = gk.team === 'red' ? clamp(this.aiDifficulty, 0.9, 1.28) : 1.0;
        const gkDelay = PHYSICS.GK_AI_REACTION_DELAY / oppScale;
        const dBall = this._getDelayedBall(gkDelay);
        const vxToward = defendSign < 0 ? -dBall.vx : dBall.vx;
        const liveVxToward = defendSign < 0 ? -this.ball.vx : this.ball.vx;
        const headingToward = vxToward > 1.2 || liveVxToward > 2.0;

        let targetZ = 0;
        let trackingShot = false;
        if (headingToward) {
          const distToGoal = Math.abs(curArc.x - this.ball.x);
          const effVx = Math.max(1.5, liveVxToward > 1.2 ? liveVxToward : vxToward);
          const timeToGoal = distToGoal / effVx;
          if (timeToGoal < 2.6) {
            trackingShot = true;
            gk._aiTrackingShot = true;
            gk._aiShotLongFactor = clamp(
              (distToGoal - this.pitch.penaltyL) / Math.max(1, this.pitch.halfL * 0.85),
              0,
              1
            );
            let predictedZ = this.ball.z + this.ball.vz * timeToGoal * 0.96;
            // If ball is actively following a curved Bezier path, sample horizontal curve intercept!
            if (this.ball.curveActive && this.ball.curveTable) {
              const totalL = this.ball.curveTable.totalLength;
              const startD = this.ball.curveDist || 0;
              let bestDx = Infinity;
              let bestPt = null;
              const steps = 24;
              for (let s = 0; s <= steps; s++) {
                const sd = startD + ((totalL - startD) * s) / steps;
                const pt = this.ball.curveTable.sampleAtDistance(sd);
                const errX = Math.abs(pt.x - curArc.x);
                if (errX < bestDx) {
                  bestDx = errX;
                  bestPt = pt;
                  predictedZ = pt.z;
                }
              }
              // Extrapolate along end tangent if the planned curve finishes short of the goal line
              if (bestPt && bestDx > 0.45 && Math.abs(bestPt.tx) > 0.12) {
                const remainT = (curArc.x - bestPt.x) / bestPt.tx;
                if (remainT > 0 && remainT < 18) {
                  predictedZ = bestPt.z + bestPt.tz * remainT;
                }
              }
            }
            // Only apply subtle human-like lateral wobble at close range; track cleanly on long shots!
            if (distToGoal <= this.pitch.penaltyL * 1.1) {
              predictedZ += Math.sin(this.simTime * 2.4 + (gk.team === 'blue' ? 0 : 1.7)) * (0.03 / oppScale);
            }
            targetZ = clamp(predictedZ, -maxZ, maxZ);

            // Predict vertical crossing height at timeToGoal (with single ground bounce approximation)
            let predictedY = this.ball.y + this.ball.vy * timeToGoal - 0.5 * PHYSICS.GRAVITY * timeToGoal * timeToGoal;
            if (predictedY < PHYSICS.BALL_RADIUS && this.ball.vy < 0 && this.ball.y > PHYSICS.BALL_RADIUS) {
              const bDisc = this.ball.vy * this.ball.vy + 2 * PHYSICS.GRAVITY * (this.ball.y - PHYSICS.BALL_RADIUS);
              const tHit = (this.ball.vy + Math.sqrt(Math.max(0, bDisc))) / PHYSICS.GRAVITY;
              if (tHit > 0 && tHit < timeToGoal) {
                const rem = timeToGoal - tHit;
                const vyAfter = Math.abs(this.ball.vy - PHYSICS.GRAVITY * tHit) * (PHYSICS.BALL_BOUNCE_Y || 0.54);
                predictedY = PHYSICS.BALL_RADIUS + vyAfter * rem - 0.5 * PHYSICS.GRAVITY * rem * rem;
              }
            }
            predictedY = Math.max(PHYSICS.BALL_RADIUS, predictedY);

            const barY = this.pitch.goalHeight || 3.15;
            const diveTriggerDist = Math.max(6.2, this.pitch.penaltyL * 1.15);
            const inLateWindow =
              timeToGoal > 0.02 &&
              (timeToGoal <= 0.44 || (distToGoal <= diveTriggerDist && timeToGoal <= 0.48));
            const readyToAct =
              gk.gkDiveCooldown <= 0 &&
              gk.gkDiveTimer <= 0 &&
              (gk.gkJumpTimer || 0) <= 0 &&
              (gk.gkRecoverTimer || 0) <= 0;

            if (inLateWindow && readyToAct) {
              const absPredZFrac = Math.abs(predictedZ) / Math.max(1, this.pitch.goalHalfW);
              const isLowFarCorner =
                absPredZFrac >= (PHYSICS.GK_LOW_CORNER_Z_FRAC || 0.62) &&
                predictedY <= (PHYSICS.GK_LOW_CORNER_MAX_Y || 1.35) &&
                Math.max(vxToward, liveVxToward) >= 8.0;
              if (isLowFarCorner && Math.abs(targetZ - gk.z) > 0.22) {
                this._triggerGkDive(gk, Math.sign(targetZ - gk.z) || Math.sign(predictedZ), false, 'low_corner_parry');
              } else if (Math.abs(targetZ - gk.z) <= 1.3 && predictedY >= 1.25 && predictedY <= barY + 0.2) {
                this._triggerGkDive(gk, 0, true, 'jump');
              } else if (Math.abs(targetZ - gk.z) > 0.42 && Math.max(vxToward, liveVxToward) > 5.5) {
                this._triggerGkDive(gk, Math.sign(targetZ - gk.z), false, 'normal');
              }
            }
          }
        }
        if (!trackingShot) {
          targetZ = clamp(dBall.z * 0.6, -maxZ * 0.75, maxZ * 0.75);
        }

        gk.gkTargetZ = targetZ;
        gk.gkUseTarget = true;
      }

      let desiredVz = 0;
      let rate = PHYSICS.GK_DECEL;
      if (gk.gkDiveTimer > 0) {
        const diveDur = PHYSICS.GK_DIVE_DURATION || 0.36;
        const midRem = Math.max(0, gk.gkDiveTimer - dt * 0.5);
        gk.gkDiveTimer = Math.max(0, gk.gkDiveTimer - dt);
        if (gk.gkDiveDir !== 0) {
          // Quadratic ease-out lateral displacement: ~21% of goal width over ~0.36s
          const diveDist = this.pitch.goalHalfW * 2 * (PHYSICS.GK_DIVE_GOAL_FRAC || 0.21);
          const remFrac = clamp(midRem / diveDur, 0, 1);
          desiredVz = gk.gkDiveDir * ((2 * diveDist) / diveDur) * remFrac;
          rate = 140.0;
        } else {
          desiredVz = 0;
          rate = PHYSICS.GK_DECEL * 3.0;
        }
        if (gk.gkDiveTimer <= 0) {
          gk.gkRecoverTimer = PHYSICS.GK_RECOVER_DURATION || 0.22;
        }
      } else if ((gk.gkRecoverTimer || 0) > 0) {
        gk.gkRecoverTimer = Math.max(0, gk.gkRecoverTimer - dt);
        desiredVz = 0;
        rate = PHYSICS.GK_DECEL * 1.8;
        if (gk.gkRecoverTimer <= 0) {
          gk.gkDiveMode = null;
        }
      } else if (gk.isBot && (gk.gkJumpTimer || 0) > 0 && gk.gkUseTarget) {
        // Subtle lateral drift during vertical leap to cover top-corner aerial finishes
        const diff = gk.gkTargetZ - gk.z;
        desiredVz = clamp(diff * 8.0, -4.8, 4.8);
        rate = PHYSICS.GK_ACCEL * 1.8;
      } else if (gk.gkUseTarget) {
        const diff = gk.gkTargetZ - gk.z;
        if (gk.isBot && gk._aiTrackingShot) {
          const oppScale = gk.team === 'red' ? clamp(this.aiDifficulty, 0.95, 1.24) : 1.0;
          const aiSpeed = PHYSICS.GK_SPEED * lerp(1.32, 1.76, gk._aiShotLongFactor || 0) * oppScale;
          desiredVz = clamp(diff * 10.5, -aiSpeed, aiSpeed);
          const speedingUp = Math.abs(desiredVz) > Math.abs(gk.vz) && (gk.vz === 0 || Math.sign(desiredVz) === Math.sign(gk.vz));
          rate = speedingUp ? PHYSICS.GK_ACCEL * 2.0 : PHYSICS.GK_DECEL * 1.4;
        } else {
          desiredVz = clamp(diff * 5.2, -PHYSICS.GK_SPEED, PHYSICS.GK_SPEED);
          const speedingUp = Math.abs(desiredVz) > Math.abs(gk.vz) && (gk.vz === 0 || Math.sign(desiredVz) === Math.sign(gk.vz));
          rate = speedingUp ? PHYSICS.GK_ACCEL : PHYSICS.GK_DECEL;
        }
      } else if (Math.abs(gk.gkInputDir) > 0.01) {
        desiredVz = gk.gkInputDir * PHYSICS.GK_SPEED;
        const speedingUp = Math.abs(desiredVz) > Math.abs(gk.vz) && (gk.vz === 0 || Math.sign(desiredVz) === Math.sign(gk.vz));
        rate = speedingUp ? PHYSICS.GK_ACCEL : PHYSICS.GK_DECEL;
      }

      // Smooth acceleration / deceleration inertia instead of instant snapping
      gk.vz += clamp(desiredVz - gk.vz, -rate * dt, rate * dt);
      gk.z += gk.vz * dt;
      if (gk.z < -maxZ) {
        gk.z = -maxZ;
        if (gk.vz < 0) gk.vz = 0;
      } else if (gk.z > maxZ) {
        gk.z = maxZ;
        if (gk.vz > 0) gk.vz = 0;
      }

      // Lock goalkeeper strictly onto the smooth curved arc facing outward into the pitch
      const nextArc = evalGkArc(this.pitch, gk.team, gk.z, defendSign);
      gk.vx = dt > 1e-5 ? (nextArc.x - gk.x) / dt : 0;
      gk.x = nextArc.x;
      gk.facing = nextArc.facing;

      if (Math.abs(gk.vz) > 0.35 && gk.gkDiveTimer <= 0) {
        gk.animPhase += Math.abs(gk.vz) * dt * 2.2;
      }
    }
  }

  _updatePushPhysics(dt) {
    // 1. Advance outfield players along their active Bezier curves or slide with friction
    for (const p of this.players) {
      if (p.role !== 'outfield') continue;

      if (p.curveActive && p.curveTable && p.stunnedTimer <= 0) {
        const prevX = p.x;
        const prevZ = p.z;
        const speedMult = p.bumpSlowTimer > 0 ? 0.72 : 1.0;
        const maxD = p.curveMaxDist > 0 ? Math.min(p.curveMaxDist, p.curveTable.totalLength) : p.curveTable.totalLength;
        p.curveDist += p.curveSpeed * speedMult * dt;
        if (p.curveDist >= maxD) {
          const endSample = p.curveTable.sampleAtDistance(maxD);
          p.x = endSample.x + (p.bumpOffX || 0);
          p.z = endSample.z + (p.bumpOffZ || 0);
          p.facing = Math.atan2(endSample.tz, endSample.tx);
          p.vx = endSample.tx * p.curveSpeed * speedMult * 0.28;
          p.vz = endSample.tz * p.curveSpeed * speedMult * 0.28;
          p.curveActive = false;
        } else {
          const s = p.curveTable.sampleAtDistance(p.curveDist);
          p.x = s.x + (p.bumpOffX || 0);
          p.z = s.z + (p.bumpOffZ || 0);
          p.facing = Math.atan2(s.tz, s.tx);
          p.vx = dt > 1e-5 ? (p.x - prevX) / dt : s.tx * p.curveSpeed * speedMult;
          p.vz = dt > 1e-5 ? (p.z - prevZ) / dt : s.tz * p.curveSpeed * speedMult;
        }
        p.animPhase += Math.hypot(p.vx, p.vz) * dt * 1.9;
      } else if (p.firstTimeShot && !this.ball.ownerId && this.ball.lastTouchTeam === p.team && p.stunnedTimer <= 0) {
        // Hold ready stance, taking a controlled intercept step onto an approaching teammate pass
        const db = Math.hypot(this.ball.x - p.x, this.ball.z - p.z);
        const origDist = Math.hypot(p.x - p.ftsOriginX, p.z - p.ftsOriginZ);
        const bSpd = Math.hypot(this.ball.vx, this.ball.vz);
        const approaching =
          bSpd < 1.2 ||
          ((this.ball.vx * (p.x - this.ball.x) + this.ball.vz * (p.z - this.ball.z)) / Math.max(1e-4, db * bSpd)) > 0.15;
        if (approaching && db < 3.6 && db > 0.32 && origDist < 1.65) {
          const sx = (this.ball.x - p.x) / db;
          const sz = (this.ball.z - p.z) / db;
          p.vx = sx * 5.2;
          p.vz = sz * 5.2;
          p.x += p.vx * dt;
          p.z += p.vz * dt;
          p.animPhase += 5.2 * dt * 1.4;
        } else {
          p.vx *= Math.exp(-PHYSICS.PLAYER_SLIDE_DRAG * dt);
          p.vz *= Math.exp(-PHYSICS.PLAYER_SLIDE_DRAG * dt);
          p.facing = Math.atan2(p.firstTimeShot.p2.z - p.z, p.firstTimeShot.p2.x - p.x);
        }
      } else {
        p.x += p.vx * dt;
        p.z += p.vz * dt;
        const decay = Math.exp(-PHYSICS.PLAYER_SLIDE_DRAG * dt);
        p.vx *= decay;
        p.vz *= decay;
        const spd = Math.hypot(p.vx, p.vz);
        if (spd > 0.5) {
          p.animPhase += spd * dt * 1.8;
          p.facing = Math.atan2(p.vz, p.vx);
        }
      }

      // Clamp outfield players within pitch walls + quarter-circle bumpers (skip in Realistic open pitch)
      const pad = p.radius + 0.08;
      if (!this.realisticRules) {
        if (p.x < -this.pitch.halfL + pad) {
          p.x = -this.pitch.halfL + pad;
          p.vx = Math.abs(p.vx) * 0.4;
        } else if (p.x > this.pitch.halfL - pad) {
          p.x = this.pitch.halfL - pad;
          p.vx = -Math.abs(p.vx) * 0.4;
        }
        if (p.z < -this.pitch.halfW + pad) {
          p.z = -this.pitch.halfW + pad;
          p.vz = Math.abs(p.vz) * 0.4;
        } else if (p.z > this.pitch.halfW - pad) {
          p.z = this.pitch.halfW - pad;
          p.vz = -Math.abs(p.vz) * 0.4;
        }
        const bev = resolveCornerBevel(p.x, p.z, this.pitch, p.radius + 0.08);
        if (bev.hit) {
          p.x = bev.x;
          p.z = bev.z;
          // Soft outward radial pinball bounce so players glide off circular corner bumpers smoothly
          const vn = p.vx * bev.nx + p.vz * bev.nz;
          if (vn < 0) {
            p.vx -= 1.6 * vn * bev.nx;
            p.vz -= 1.6 * vn * bev.nz;
            if (-vn > 0.4) {
              p.vx += bev.nx * 1.2;
              p.vz += bev.nz * 1.2;
            }
          } else {
            p.vx += bev.nx * 0.9;
            p.vz += bev.nz * 0.9;
          }
          if (p.curveActive) {
            p.bumpOffX = clamp((p.bumpOffX || 0) + bev.nx * 0.14, -0.95, 0.95);
            p.bumpOffZ = clamp((p.bumpOffZ || 0) + bev.nz * 0.14, -0.95, 0.95);
          }
        }
      } else {
        // Keep outfielders within generous touchline/endline apron in Realistic Mode
        p.x = clamp(p.x, -this.pitch.halfL - 1.5, this.pitch.halfL + 1.5);
        p.z = clamp(p.z, -this.pitch.halfW - 1.5, this.pitch.halfW + 1.5);
      }
    }

    // 2. Player-to-player elastic collisions with lateral sidestep push & moderate distance penalty
    for (let i = 0; i < this.players.length; i++) {
      for (let j = i + 1; j < this.players.length; j++) {
        const a = this.players[i];
        const b = this.players[j];
        if (a.role === 'gk' && b.role === 'gk') continue;
        const dx = b.x - a.x;
        const dz = b.z - a.z;
        const dist = Math.hypot(dx, dz);
        const minDist = a.radius + b.radius;
        if (dist < minDist) {
          const nx = dist > 1e-5 ? dx / dist : 1;
          const nz = dist > 1e-5 ? dz / dist : 0;
          const overlap = minDist - dist;

          if (a.role === 'gk') {
            b.x += nx * overlap;
            b.z += nz * overlap;
            b.vx += nx * 4.5;
            b.vz += nz * 4.5;
            b.curveActive = false;
            continue;
          }
          if (b.role === 'gk') {
            a.x -= nx * overlap;
            a.z -= nz * overlap;
            a.vx -= nx * 4.5;
            a.vz -= nz * 4.5;
            a.curveActive = false;
            continue;
          }

          const spdA = Math.hypot(a.vx, a.vz);
          const spdB = Math.hypot(b.vx, b.vz);
          const aIsMover = spdA > 1.8 && spdB < 0.85;
          const bIsMover = spdB > 1.8 && spdA < 0.85;

          if (aIsMover || bIsMover) {
            // Lateral sidestep push: do NOT bulldoze stationary players straight forward!
            const mover = aIsMover ? a : b;
            const stat = aIsMover ? b : a;
            const mvSpd = aIsMover ? spdA : spdB;
            const mvx = mover.vx / (mvSpd || 1);
            const mvz = mover.vz / (mvSpd || 1);
            let px = -mvz;
            let pz = mvx;
            const toStatX = stat.x - mover.x;
            const toStatZ = stat.z - mover.z;
            if (px * toStatX + pz * toStatZ < 0) {
              px = -px;
              pz = -pz;
            }
            // Gently sidestep stationary player perpendicular to mover's path
            stat.x += px * overlap * 0.35;
            stat.z += pz * overlap * 0.35;
            stat.vx = px * 0.9;
            stat.vz = pz * 0.9;
            // Slide mover around the opposite lateral side cleanly
            mover.x -= px * overlap * 0.65;
            mover.z -= pz * overlap * 0.65;
            if (mover.curveActive) {
              mover.bumpOffX = clamp((mover.bumpOffX || 0) - px * 0.16, -0.85, 0.85);
              mover.bumpOffZ = clamp((mover.bumpOffZ || 0) - pz * 0.16, -0.85, 0.85);
            }
          } else {
            a.x -= nx * overlap * 0.5;
            a.z -= nz * overlap * 0.5;
            b.x += nx * overlap * 0.5;
            b.z += nz * overlap * 0.5;
          }

          const rvx = b.vx - a.vx;
          const rvz = b.vz - a.vz;
          const relNormal = rvx * nx + rvz * nz;
          if (relNormal < 0) {
            const impulse = Math.max(2.0, -relNormal * 0.72);
            a.bumpAnim = 1.0;
            b.bumpAnim = 1.0;
            a.bumpSlowTimer = 0.34;
            b.bumpSlowTimer = 0.34;

            // Moderate travel distance penalty (~25%–35% of remaining curve distance depending on angle)
            const applyDistPenalty = (p) => {
              if (!p.curveActive || (p.bumpCooldown || 0) > 0 || p.curveMaxDist <= p.curveDist) return;
              const pSpd = Math.hypot(p.vx, p.vz) || 1;
              const headOn = Math.abs((p.vx / pSpd) * nx + (p.vz / pSpd) * nz);
              const frac = lerp(0.24, 0.35, clamp(headOn, 0, 1));
              const rem = p.curveMaxDist - p.curveDist;
              p.curveMaxDist = Math.max(p.curveDist + 0.18, p.curveMaxDist - rem * frac);
              p.bumpCooldown = 0.25;
            };
            applyDistPenalty(a);
            applyDistPenalty(b);

            if (!aIsMover && !bIsMover) {
              if (a.curveActive) {
                a.bumpOffX = clamp((a.bumpOffX || 0) - nx * 0.2, -0.85, 0.85);
                a.bumpOffZ = clamp((a.bumpOffZ || 0) - nz * 0.2, -0.85, 0.85);
              } else {
                a.vx -= nx * impulse * 0.55;
                a.vz -= nz * impulse * 0.55;
              }
              if (b.curveActive) {
                b.bumpOffX = clamp((b.bumpOffX || 0) + nx * 0.2, -0.85, 0.85);
                b.bumpOffZ = clamp((b.bumpOffZ || 0) + nz * 0.2, -0.85, 0.85);
              } else {
                b.vx += nx * impulse * 0.55;
                b.vz += nz * impulse * 0.55;
              }
            }

            if (impulse > 2.8) {
              this._emit('bump', { x: (a.x + b.x) * 0.5, z: (a.z + b.z) * 0.5, intensity: clamp(impulse / 10, 0.3, 1) });
            }

            // Directional tackle / steal rule: ONLY front ±90° hemisphere (dot(carrierFwd, toTackler) >= 0)!
            if (a.team !== b.team && impulse >= PHYSICS.STEAL_BUMP_SPEED) {
              const trySteal = (carrier, tackler, toTx, toTz) => {
                const cfx = Math.cos(carrier.facing);
                const cfz = Math.sin(carrier.facing);
                if (cfx * toTx + cfz * toTz < 0) return false;
                carrier.pickupCooldown = 0.45;
                this.ball.ownerId = tackler.id;
                this._recordBallTouch(tackler);
                this._snapBallToOwner(tackler);
                this._emit('tackle', { team: tackler.team, x: tackler.x, z: tackler.z });
                return true;
              };
              if (this.ball.ownerId === a.id) {
                trySteal(a, b, nx, nz);
              } else if (this.ball.ownerId === b.id) {
                trySteal(b, a, -nx, -nz);
              }
            }
          }
        }
      }
    }

    const prevBallX = this.ball.x;
    const prevBallY = this.ball.y;

    // 3. Advance the ball
    const owner = this.ball.ownerId ? this.getPlayer(this.ball.ownerId) : null;
    if (owner) {
      this._snapBallToOwner(owner);
      this.ball.vx = owner.vx;
      this.ball.vz = owner.vz;
      this.ball.vy = 0;
      this.ball.y = PHYSICS.BALL_RADIUS;
    } else {
      if (this.ball.curveActive && this.ball.curveTable) {
        this.ball.curveDist += this.ball.curveSpeed * dt;
        const minCurveSpd = this.ball.curveAction === 'shoot' ? 9.5 : 5.5;
        this.ball.curveSpeed = Math.max(
          minCurveSpd,
          this.ball.curveSpeed * Math.exp(-0.28 * (this.ball.dragMult || 1) * dt)
        );
        if (this.ball.curveDist >= this.ball.curveTable.totalLength) {
          const endSample = this.ball.curveTable.sampleAtDistance(this.ball.curveTable.totalLength);
          this.ball.x = endSample.x;
          this.ball.z = endSample.z;
          this.ball.vx = endSample.tx * this.ball.curveSpeed * 0.88;
          this.ball.vz = endSample.tz * this.ball.curveSpeed * 0.88;
          this.ball.curveActive = false;
        } else {
          const s = this.ball.curveTable.sampleAtDistance(this.ball.curveDist);
          this.ball.x = s.x;
          this.ball.z = s.z;
          this.ball.vx = s.tx * this.ball.curveSpeed;
          this.ball.vz = s.tz * this.ball.curveSpeed;
        }
      } else {
        this.ball.x += this.ball.vx * dt;
        this.ball.z += this.ball.vz * dt;
        const drag = Math.exp(-PHYSICS.GRASS_DRAG * (this.ball.dragMult || 1) * dt);
        this.ball.vx *= drag;
        this.ball.vz *= drag;
      }

      // Vertical bounce physics + backspin brake on landing (open sky in all arenas)
      this.ball.vy -= PHYSICS.GRAVITY * dt;
      this.ball.y += this.ball.vy * dt;
      if (this.ball.y <= PHYSICS.BALL_RADIUS) {
        this.ball.y = PHYSICS.BALL_RADIUS;
        if (this.ball.vy < -2.2) {
          this.ball.vy = -this.ball.vy * PHYSICS.BALL_BOUNCE_Y;
          if (this.ball.backspin > 0) {
            const brake = Math.max(0.55, 1 - PHYSICS.BACKSPIN_BOUNCE_BRAKE * this.ball.backspin);
            this.ball.vx *= brake;
            this.ball.vz *= brake;
            this.ball.curveSpeed *= brake;
            this.ball.backspin *= 0.4;
          }
        } else {
          this.ball.vy = 0;
        }
      }

      // Record brief visual trail for fast / curved balls
      const spd = Math.hypot(this.ball.vx, this.ball.vz);
      if (this.ball.curveActive || spd > 10) {
        this.ball.trail.push({ x: this.ball.x, y: this.ball.y, z: this.ball.z });
        if (this.ball.trail.length > 18) this.ball.trail.shift();
      } else if (this.ball.trail.length > 0) {
        this.ball.trail.shift();
      }
    }

    // 4. Resolve Ball Collisions (Goalposts, Goalkeepers, Outfield, Walls, Goals)
    if (!this.ball.ownerId) {
      this._resolveBallGoalposts();
      this._resolveBallGoalkeepers();
      this._resolveBallOutfieldPickups();
      this._resolveBallWallsAndGoals(prevBallX, prevBallY);
    }
  }

  _snapBallToOwner(owner) {
    const fx = Math.cos(owner.facing);
    const fz = Math.sin(owner.facing);
    const inHands = owner.role === 'gk' && owner.gkBallMode === 'hands';
    const offset = inHands ? 0.72 : PHYSICS.POSSESSION_OFFSET;
    this.ball.x = owner.x + fx * offset;
    this.ball.z = owner.z + fz * offset;
    this.ball.y = inHands ? 0.96 : PHYSICS.BALL_RADIUS;
    // Keep owned ball inside pitch bounds & clear of corner bumpers (skip bumpers in Realistic Mode)
    const maxL = this.pitch.halfL - PHYSICS.BALL_RADIUS - 0.1;
    const maxW = this.pitch.halfW - PHYSICS.BALL_RADIUS - 0.1;
    this.ball.x = clamp(this.ball.x, -maxL, maxL);
    this.ball.z = clamp(this.ball.z, -maxW, maxW);
    if (!this.realisticRules) {
      const bev = resolveCornerBevel(this.ball.x, this.ball.z, this.pitch, PHYSICS.BALL_RADIUS + 0.06);
      if (bev.hit) {
        this.ball.x = bev.x;
        this.ball.z = bev.z;
      }
    }
  }

  _resolveBallGoalposts() {
    const posts = [
      { x: -this.pitch.halfL, z: -this.pitch.goalHalfW },
      { x: -this.pitch.halfL, z: this.pitch.goalHalfW },
      { x: this.pitch.halfL, z: -this.pitch.goalHalfW },
      { x: this.pitch.halfL, z: this.pitch.goalHalfW },
    ];
    for (const post of posts) {
      const dx = this.ball.x - post.x;
      const dz = this.ball.z - post.z;
      const dist = Math.hypot(dx, dz);
      const minDist = PHYSICS.BALL_RADIUS + PHYSICS.POST_RADIUS;
      if (dist < minDist) {
        const nx = dist > 1e-5 ? dx / dist : 1;
        const nz = dist > 1e-5 ? dz / dist : 0;
        this.ball.x = post.x + nx * minDist;
        this.ball.z = post.z + nz * minDist;
        const vn = this.ball.vx * nx + this.ball.vz * nz;
        if (vn < 0) {
          this.ball.vx -= (1 + PHYSICS.POST_RESTITUTION) * vn * nx;
          this.ball.vz -= (1 + PHYSICS.POST_RESTITUTION) * vn * nz;
        }
        this.ball.curveActive = false;
        this._emit('post', { x: post.x, z: post.z });
      }
    }
  }

  _resolveBallGoalkeepers() {
    for (const gk of this.players) {
      if (gk.role !== 'gk') continue;
      if (gk.id === this.ball.kickImmunityId && this.ball.kickImmunityTimer > 0) continue;
      const isJumping = (gk.gkJumpTimer || 0) > 0;
      const isDiving = gk.gkDiveTimer > 0;
      // Full physics-based GK reach envelope — no artificial top-corner nerf!
      const reachH = isJumping
        ? (PHYSICS.GK_JUMP_REACH_HEIGHT || 3.35)
        : isDiving
          ? (PHYSICS.GK_DIVE_REACH_HEIGHT || 3.18)
          : PHYSICS.GK_REACH_HEIGHT;
      if (this.ball.y > reachH) continue;
      let dist;
      let dx;
      let dz;
      let minDist;

      if (isDiving) {
        const arc = evalGkArc(this.pitch, gk.team, gk.z, this.getTeamDefendSign(gk.team));
        let ax, az, bx, bz;
        if (gk.gkDiveDir === 0) {
          ax = gk.x - arc.tx * 0.65;
          az = gk.z - arc.tz * 0.65;
          bx = gk.x + arc.tx * 0.65;
          bz = gk.z + arc.tz * 0.65;
        } else {
          const d = Math.sign(gk.gkDiveDir);
          const diveReach = 1.34;
          ax = gk.x - arc.tx * d * 0.15;
          az = gk.z - arc.tz * d * 0.15;
          bx = gk.x + arc.tx * d * diveReach;
          bz = gk.z + arc.tz * d * diveReach;
        }
        dist = minDistToSegment(ax, az, bx, bz, this.ball.x, this.ball.z);
        dx = this.ball.x - gk.x;
        dz = this.ball.z - gk.z;
        minDist = PHYSICS.BALL_RADIUS + gk.radius * 1.06;
      } else {
        dx = this.ball.x - gk.x;
        dz = this.ball.z - gk.z;
        dist = Math.hypot(dx, dz);
        if (isJumping) {
          minDist = PHYSICS.BALL_RADIUS + gk.radius + 0.34;
        } else {
          minDist = PHYSICS.BALL_RADIUS + gk.radius + 0.2;
        }
      }

      if (dist < minDist) {
        const fromTeammate = (this.ball.lastTouch?.team || this.ball.lastTouchTeam) === gk.team;
        const ballSpd = Math.hypot(this.ball.vx, this.ball.vz);
        const absBallZFrac = Math.abs(this.ball.z) / Math.max(1, this.pitch.goalHalfW);
        const isLowFarCornerHit =
          !fromTeammate &&
          this.ball.y <= (PHYSICS.GK_LOW_CORNER_MAX_Y || 1.35) &&
          ballSpd >= 8.5 &&
          (absBallZFrac >= (PHYSICS.GK_LOW_CORNER_Z_FRAC || 0.62) || gk.gkDiveMode === 'low_corner_parry');

        if (!fromTeammate) {
          const shooterId = this.ball.lastShooterId || this.ball.lastTouch?.playerId;
          const shooter = shooterId ? this.players.find((pl) => pl.id === shooterId) : null;
          if (shooter && shooter.isBot && shooter.team !== gk.team) {
            shooter.aiShotCooldown = 1;
          }
        }
        this.ball.lastShooterId = null;

        // Low Far-Corner Parry ("Uzanıp Yana Çelme"): forceful lateral deflection wide toward corner/sideline
        if (isLowFarCornerHit) {
          const sideSign = Math.sign(this.ball.z || gk.gkDiveDir || 1) || 1;
          const defendSign = this.getTeamDefendSign(gk.team);
          const parrySpd = clamp(ballSpd * 0.54, 9.0, 14.0);
          this.ball.x += -defendSign * 0.3;
          this.ball.z += sideSign * 0.34;
          this.ball.vx = -defendSign * parrySpd * 0.38;
          this.ball.vz = sideSign * parrySpd * 0.92;
          this.ball.vy = clamp(2.6 + ballSpd * 0.08, 2.6, 4.5);
          this.ball.ownerId = null;
          this.ball.curveActive = false;
          this.ball.trail = [];
          this.ball.kickImmunityId = gk.id;
          this.ball.kickImmunityTimer = 0.28;
          this._recordBallTouch(gk);
          gk.gkDiveMode = 'low_corner_parry';
          gk.gkDiveDir = sideSign;
          if (gk.gkDiveTimer <= 0) gk.gkDiveTimer = PHYSICS.GK_DIVE_DURATION;
          gk.kickAnim = 0.55;
          if (this.phase === 'push' && this.phaseTimer < 0.9) {
            this.phaseTimer = 0.9;
          }
          this._emit('save', {
            team: gk.team,
            x: this.ball.x,
            z: this.ball.z,
            diving: true,
            parry: true,
          });
          return;
        }

        this.ball.ownerId = gk.id;
        this.ball.curveActive = false;
        this.ball.loftedPass = false;
        this.ball.trail = [];
        this.ball.vx = 0;
        this.ball.vz = 0;
        this.ball.vy = 0;
        gk.gkHasBall = true;
        // Back-pass from teammate -> foot control only! Opponent shot/ball -> catch in hands!
        gk.gkBallMode = fromTeammate ? 'feet' : 'hands';
        gk.ready = false;
        this._recordBallTouch(gk);
        this._snapBallToOwner(gk);
        gk.kickAnim = 0.7;
        // Shorten remaining push timer cleanly so distribution planning starts promptly
        if (this.phase === 'push' && this.phaseTimer > 0.45) {
          this.phaseTimer = 0.45;
        }
        this._emit(fromTeammate ? 'pass' : 'save', {
          team: gk.team,
          x: this.ball.x,
          z: this.ball.z,
          diving: gk.gkDiveTimer > 0 || (gk.gkJumpTimer || 0) > 0,
        });
        return;
      }
    }
  }

  _resolveBallOutfieldPickups() {
    // First-time volley ("Gelişine Şut") check has a generous height & reach window!
    if (this.ball.y > PHYSICS.PLAYER_HEIGHT + 0.45) return;
    for (const p of this.players) {
      if (p.role !== 'outfield') continue;
      if (p.id === this.ball.kickImmunityId && this.ball.kickImmunityTimer > 0) continue;
      if (p.pickupCooldown > 0) continue;

      const dx = this.ball.x - p.x;
      const dz = this.ball.z - p.z;
      const dist = Math.hypot(dx, dz);

      // Event-Chained One-Touch Shot ("Gelişine Şut"): triggers automatically on teammate pass!
      if (p.firstTimeShot && this.ball.lastTouchTeam === p.team) {
        const volleyDist = p.radius + PHYSICS.BALL_RADIUS + 0.68;
        if (dist < volleyDist) {
          const fts = p.firstTimeShot;
          p.firstTimeShot = null;
          const liveShot = buildPlanFromAim(
            { x: this.ball.x, z: this.ball.z },
            fts.p2,
            'shoot',
            this.pitch,
            fts.hitX || 0,
            fts.hitY || 0
          );
          if (liveShot) {
            this._launchBallCurve(p, liveShot, 'first_time_shot');
            p.facing = Math.atan2(liveShot.p2.z - p.z, liveShot.p2.x - p.x);
            p.kickAnim = 1.0;
            // Guarantee enough remaining PUSH! time for the chained shot to reach goal / GK
            if (this.phaseTimer < 1.65) {
              this.phaseTimer = 1.65;
              this.phaseDuration = Math.max(this.phaseDuration, this.phaseElapsed + this.phaseTimer);
            }
            return;
          }
        }
      }

      const isCushionableLoft =
        this.ball.loftedPass &&
        this.ball.vy <= 1.2 &&
        this.ball.lastTouchTeam === p.team &&
        this.ball.lastTouch?.playerId !== p.id &&
        this.ball.y <= PHYSICS.PLAYER_HEIGHT + 0.35;
      if (this.ball.y > PHYSICS.PLAYER_HEIGHT && !isCushionableLoft) continue;
      const minDist = p.radius + PHYSICS.BALL_RADIUS + (isCushionableLoft ? 0.34 : 0.14);
      if (dist < minDist) {
        const ballSpd = Math.hypot(this.ball.vx, this.ball.vz);
        // Very fast rocket shots bounce off defenders' bodies cleanly instead of magically gluing
        if (ballSpd > PHYSICS.BLOCK_SPEED_THRESHOLD && p.team !== this.ball.lastTouchTeam) {
          const shooterId = this.ball.lastShooterId || this.ball.lastTouch?.playerId;
          const shooter = shooterId ? this.players.find((pl) => pl.id === shooterId) : null;
          if (shooter && shooter.isBot && shooter.team !== p.team) {
            shooter.aiShotCooldown = 1;
          }
          this.ball.lastShooterId = null;
          const nx = dist > 1e-5 ? dx / dist : 1;
          const nz = dist > 1e-5 ? dz / dist : 0;
          this.ball.x = p.x + nx * (minDist + 0.08);
          this.ball.z = p.z + nz * (minDist + 0.08);
          const vn = this.ball.vx * nx + this.ball.vz * nz;
          if (vn < 0) {
            this.ball.vx -= 1.65 * vn * nx;
            this.ball.vz -= 1.65 * vn * nz;
          }
          this.ball.vx *= 0.72;
          this.ball.vz *= 0.72;
          this.ball.curveActive = false;
          this.ball.loftedPass = false;
          this._recordBallTouch(p);
          p.bumpAnim = 1.0;
          this._emit('bump', { x: this.ball.x, z: this.ball.z, intensity: 0.7 });
        } else {
          const fromTeammatePass = this.ball.lastTouchTeam === p.team && this.ball.lastTouch?.playerId !== p.id;
          if (fromTeammatePass) {
            p.aiReceivedPassTurn = this.turnNumber + 1;
          }
          this.ball.lastShooterId = null;
          this.ball.ownerId = p.id;
          this._recordBallTouch(p);
          this.ball.curveActive = false;
          this.ball.loftedPass = false;
          this.ball.vx = 0;
          this.ball.vz = 0;
          this.ball.vy = 0;
          this.ball.trail = [];
          this._snapBallToOwner(p);
          p.kickAnim = 0.55;
        }
        return;
      }
    }
  }

  _resolveBallWallsAndGoals(prevBallX = this.ball.x, prevBallY = this.ball.y) {
    const r = PHYSICS.BALL_RADIUS;
    const isHalisaha = this.arena === 'halisaha' && !this.realisticRules;
    const isOpenGoalLine = !isHalisaha && !this.realisticRules; // Sokak & Orman Normal Mode
    const fenceCfg = isOpenGoalLine ? ARENA_END_FENCES[this.arena] : null;
    const inGoalMouthZ = Math.abs(this.ball.z) < this.pitch.goalHalfW - r * 0.25;
    const barY = this.pitch.goalHeight || 3.15;
    const crossingLeft = this.ball.x < -this.pitch.halfL - r * 0.35;
    const crossingRight = this.ball.x > this.pitch.halfL + r * 0.35;

    const handleGoalLineExit = (exitLeft) => {
      const attackingTeam = exitLeft
        ? (this.sidesSwapped ? 'blue' : 'red')
        : (this.sidesSwapped ? 'red' : 'blue');
      const defendingTeam = attackingTeam === 'blue' ? 'red' : 'blue';
      const ltTeam = this.ball.lastTouch?.team || this.ball.lastTouchTeam || attackingTeam;
      if (ltTeam === attackingTeam) {
        this._scheduleRestart({
          kind: 'out',
          source: 'goal_line',
          mode: 'gk',
          team: defendingTeam,
          exitX: this.ball.x,
          exitZ: this.ball.z,
          exitY: this.ball.y,
        });
      } else {
        this._scheduleRestart({
          kind: 'corner',
          source: 'goal_line',
          mode: this.realisticRules ? 'corner_arc' : 'gk',
          team: attackingTeam,
          exitX: this.ball.x,
          exitZ: this.ball.z,
          exitY: this.ball.y,
        });
      }
    };

    // 1. Goal Scoring & Goal-Line Exits
    if (crossingLeft || crossingRight) {
      const scoringTeam = crossingLeft
        ? (this.sidesSwapped ? 'blue' : 'red')
        : (this.sidesSwapped ? 'red' : 'blue');

      if (inGoalMouthZ) {
        if (this.ball.y <= barY) {
          if (!this.isClientReplica) this._registerGoal(scoringTeam);
          return;
        }
        if (this.ball.y <= barY + r * 0.72) {
          // Crisp crossbar rebound
          this.ball.x = crossingLeft ? -this.pitch.halfL + r : this.pitch.halfL - r;
          this.ball.vx = -this.ball.vx * PHYSICS.POST_RESTITUTION;
          this.ball.vy = Math.abs(this.ball.vy) * 0.35 + 1.5;
          this.ball.curveActive = false;
          this._emit('post', { x: this.ball.x, z: this.ball.z });
          return;
        }
        if (isHalisaha) {
          // Enclosed Halısaha cage rebounds high shots cleanly back into play — zero out/corner!
          this.ball.x = crossingLeft ? -this.pitch.halfL + r : this.pitch.halfL - r;
          this.ball.vx = -this.ball.vx * PHYSICS.WALL_RESTITUTION * 0.55;
          this.ball.curveActive = false;
          this._emit('bounce', { x: this.ball.x, z: this.ball.z });
          return;
        }
        handleGoalLineExit(crossingLeft);
        return;
      } else if (this.realisticRules) {
        // Entire opposite goal-line ends act as open goal-line exits on Realistic Mode!
        handleGoalLineExit(crossingLeft);
        return;
      }
    }

    // 1b. Sokak (wire fence) & Orman (wooden fence) height-gated endline collision beside the goals
    if (isOpenGoalLine && fenceCfg && !inGoalMouthZ) {
      const fenceX = this.pitch.halfL + fenceCfg.xOffset;
      const contactX = fenceX - r;
      const absX = Math.abs(this.ball.x);
      const absPrevX = Math.abs(prevBallX);
      if (absX >= contactX) {
        // Swept height at exact fence contact plane to prevent fast-shot tunneling
        let bottomY = this.ball.y - r;
        if (absPrevX < contactX && absX > absPrevX + 1e-5) {
          const tCross = clamp((contactX - absPrevX) / (absX - absPrevX), 0, 1);
          bottomY = prevBallY + (this.ball.y - prevBallY) * tCross - r;
        }
        if (bottomY < fenceCfg.topY && absPrevX < fenceX) {
          // Below/at fence height: solid physical rebound back into play (NO AUT/KORNER!)
          const signX = this.ball.x < 0 ? -1 : 1;
          this.ball.x = signX * contactX;
          if (signX * this.ball.vx > 0) {
            this.ball.vx = -this.ball.vx * fenceCfg.restitution;
            this.ball.vz *= 0.92;
            this.ball.curveActive = false;
            this._emit('bounce', { x: this.ball.x, z: this.ball.z });
          }
        } else if (absX > fenceX + r * 0.35) {
          // Strictly above fence height: ball clears fence, escapes into street/forest, triggers AUT/KORNER!
          handleGoalLineExit(this.ball.x < 0);
          return;
        }
      }
    }

    // 2. Realistic Mode open sidelines ONLY -> Taç (Throw-in).
    // Sokak, Orman, and Halısaha all use solid sidelines (±Z) below!
    if (this.realisticRules) {
      if (Math.abs(this.ball.z) > this.pitch.halfW + r * 0.45) {
        const ltTeam = this.ball.lastTouch?.team || this.ball.lastTouchTeam || 'blue';
        const otherTeam = ltTeam === 'blue' ? 'red' : 'blue';
        this._scheduleRestart({
          kind: 'throw_in',
          mode: 'throw_in',
          team: otherTeam,
          exitX: this.ball.x,
          exitZ: this.ball.z,
          exitY: this.ball.y,
        });
      }
      return;
    }

    // 3. Normal Mode Sidelines (100% solid walls — never throw-ins!)
    const sideBound = this.pitch.halfW;
    if (this.ball.z < -sideBound + r) {
      this.ball.z = -sideBound + r;
      if (this.ball.vz < 0) {
        this.ball.vz = -this.ball.vz * PHYSICS.WALL_RESTITUTION;
        this.ball.curveActive = false;
        this._emit('bounce', { x: this.ball.x, z: this.ball.z });
      }
    } else if (this.ball.z > sideBound - r) {
      this.ball.z = sideBound - r;
      if (this.ball.vz > 0) {
        this.ball.vz = -this.ball.vz * PHYSICS.WALL_RESTITUTION;
        this.ball.curveActive = false;
        this._emit('bounce', { x: this.ball.x, z: this.ball.z });
      }
    }

    // 4. Solid end walls ONLY on enclosed Halısaha (Sokak & Orman use full open goal-line exits above)
    if (!inGoalMouthZ && isHalisaha) {
      if (this.ball.x < -this.pitch.halfL + r) {
        this.ball.x = -this.pitch.halfL + r;
        if (this.ball.vx < 0) {
          this.ball.vx = -this.ball.vx * PHYSICS.WALL_RESTITUTION;
          this.ball.curveActive = false;
          this._emit('bounce', { x: this.ball.x, z: this.ball.z });
        }
      } else if (this.ball.x > this.pitch.halfL - r) {
        this.ball.x = this.pitch.halfL - r;
        if (this.ball.vx > 0) {
          this.ball.vx = -this.ball.vx * PHYSICS.WALL_RESTITUTION;
          this.ball.curveActive = false;
          this._emit('bounce', { x: this.ball.x, z: this.ball.z });
        }
      }
    }

    // Circular Pinball Corner Bumpers (exact radial normal reflection; disabled in Realistic Mode!)
    if (!this.realisticRules) {
      const bev = resolveCornerBevel(this.ball.x, this.ball.z, this.pitch, r);
      if (bev.hit) {
        this.ball.x = bev.x;
        this.ball.z = bev.z;
        const vn = this.ball.vx * bev.nx + this.ball.vz * bev.nz;
        if (vn < 0) {
          const rest = 0.88;
          this.ball.vx -= (1 + rest) * vn * bev.nx;
          this.ball.vz -= (1 + rest) * vn * bev.nz;
          const spd = Math.hypot(this.ball.vx, this.ball.vz);
          if (spd < 2.2) {
            this.ball.vx = bev.nx * 2.2;
            this.ball.vz = bev.nz * 2.2;
          }
          this.ball.curveActive = false;
          this._emit('bounce', { x: this.ball.x, z: this.ball.z });
        }
      }
    }
  }

  _registerGoal(scoringTeam) {
    this.score[scoringTeam] += 1;
    this.lastScorerTeam = scoringTeam;
    this.lastGoalSideSign = Math.sign(this.ball.x) || this.getTeamAttackDir(scoringTeam);
    this.ball.curveActive = false;
    this.ball.ownerId = null;
    // Unified physical net entry damping across all arenas (including Sokak)
    this.ball.vx *= 0.36;
    this.ball.vz *= 0.36;
    this.ball.vy = clamp(this.ball.vy * 0.45, -4.0, 3.2);

    const lt = this.ball.lastTouch;
    const pt = this.ball.prevTouch;
    const isOwnGoal = Boolean(lt && lt.team !== scoringTeam);
    const scorer = !isOwnGoal && lt && lt.team === scoringTeam ? lt : null;
    const assister =
      !isOwnGoal && scorer && pt && pt.team === scoringTeam && pt.playerId !== scorer.playerId
        ? pt
        : null;

    if (this.isGoldenGoal) {
      this.goldenGoalWon = true;
    }

    this._emit('goal', {
      team: scoringTeam,
      score: { ...this.score },
      isOwnGoal,
      goldenGoal: this.isGoldenGoal,
      scorerId: scorer ? scorer.playerId : null,
      scorerName: scorer ? scorer.name : null,
      scorerUid: scorer ? scorer.uid : null,
      assisterId: assister ? assister.playerId : null,
      assisterName: assister ? assister.name : null,
      assisterUid: assister ? assister.uid : null,
    });

    // 90-minute match clock: no first-to-5 early win — always celebrate and continue!
    this.phase = 'goal';
    this.phaseDuration = TIMINGS.GOAL_CELEBRATION_DURATION;
    this.phaseTimer = TIMINGS.GOAL_CELEBRATION_DURATION;
    this.phaseElapsed = 0;
  }

  _updateGoalCelebrationBall(dt) {
    const r = PHYSICS.BALL_RADIUS;
    const sign = this.lastGoalSideSign || (this.lastScorerTeam ? this.getTeamAttackDir(this.lastScorerTeam) : 1);
    const goalH = this.pitch.goalHeight || 3.15;
    const gDepth = this.pitch.goalDepth;
    const topDepth = gDepth * 0.42;

    this.ball.x += this.ball.vx * dt;
    this.ball.z += this.ball.vz * dt;
    this.ball.vy -= PHYSICS.GRAVITY * dt;
    this.ball.y += this.ball.vy * dt;

    const dragRate = 3.2;
    this.ball.vx *= Math.exp(-dragRate * dt);
    this.ball.vz *= Math.exp(-dragRate * dt);

    // Top roof net containment
    const maxY = goalH - r;
    if (this.ball.y > maxY) {
      this.ball.y = maxY;
      if (this.ball.vy > 0) {
        this.ball.vy = -Math.abs(this.ball.vy) * 0.25;
        this.ball.vx *= 0.65;
        this.ball.vz *= 0.65;
      }
    }

    // Ground floor inside goal pocket
    if (this.ball.y < r) {
      this.ball.y = r;
      if (this.ball.vy < 0) {
        const bounceVy = Math.abs(this.ball.vy) * 0.4;
        this.ball.vy = bounceVy < 0.35 ? 0 : bounceVy;
      }
      this.ball.vx *= 0.9;
      this.ball.vz *= 0.9;
    }

    // Sloped back net matching the exact 3D futsal goal mesh depth at current ball height
    const yFrac = clamp(this.ball.y / Math.max(0.1, goalH), 0, 1);
    const netDepthAtY = gDepth - yFrac * (gDepth - topDepth);
    const minNetX = sign * (this.pitch.halfL + r * 0.45);
    const maxNetX = sign * (this.pitch.halfL + Math.max(r * 1.15, netDepthAtY - r));
    if (sign > 0) {
      if (this.ball.x < minNetX) {
        this.ball.x = minNetX;
        if (this.ball.vx < 0) this.ball.vx = Math.abs(this.ball.vx) * 0.22;
      }
      if (this.ball.x > maxNetX) {
        this.ball.x = maxNetX;
        if (this.ball.vx > 0) {
          this.ball.vx = -Math.abs(this.ball.vx) * 0.22;
          this.ball.vz *= 0.55;
          this.ball.vy *= 0.55;
        }
      }
    } else {
      if (this.ball.x > minNetX) {
        this.ball.x = minNetX;
        if (this.ball.vx > 0) this.ball.vx = -Math.abs(this.ball.vx) * 0.22;
      }
      if (this.ball.x < maxNetX) {
        this.ball.x = maxNetX;
        if (this.ball.vx < 0) {
          this.ball.vx = Math.abs(this.ball.vx) * 0.22;
          this.ball.vz *= 0.55;
          this.ball.vy *= 0.55;
        }
      }
    }

    // Left & right side nets containment
    const maxZ = this.pitch.goalHalfW - r;
    if (Math.abs(this.ball.z) > maxZ) {
      this.ball.z = Math.sign(this.ball.z) * maxZ;
      this.ball.vz = -this.ball.vz * 0.25;
      this.ball.vx *= 0.65;
    }
  }

  // ==================== UTILITY AI + DYNAMIC TEAM ROLES (OUTFIELD) ====================
  // Delegates all outfield bot planning (Support Spots, Press/Cover roles, 4-action Utility AI brain)
  // to OutfieldUtilityAI (zero per-frame GC allocations, throttled cadence, anti-jitter hysteresis).
  // Goalkeeper AI & distribution remain untouched below.
  _computeAllBotPlans(onlyTeam = null, force = true) {
    if (this.aiBrain) {
      this.aiBrain.computeTeamPlans(this, onlyTeam, force);
    }

    // AI GK distribution plan when holding the ball (catch, restart, or teammate back-pass)
    for (const gk of this.players) {
      if (gk.role !== 'gk' || !gk.isBot || this.ball.ownerId !== gk.id || this.phase !== 'plan') continue;
      const mates = this.players.filter((m) => m.team === gk.team && m.role === 'outfield');
      if (mates.length === 0) continue;
      const opps = this.players.filter((o) => o.team !== gk.team && o.role === 'outfield');
      let bestTarget = null;
      let bestScore = -999;
      for (const m of mates) {
        const dest = m.plan?.p2 || { x: m.x, z: m.z };
        const d = dist2D(gk.x, gk.z, dest.x, dest.z);
        if (d > PHYSICS.MAX_PASS_RANGE * 0.95) continue;
        let oppClear = 99;
        for (const o of opps) {
          oppClear = Math.min(oppClear, minDistToSegment(gk.x, gk.z, dest.x, dest.z, o.x, o.z));
        }
        const score = Math.min(oppClear, 6) * 2.5 - Math.abs(d - 8) * 0.25;
        if (score > bestScore) {
          bestScore = score;
          bestTarget = dest;
        }
      }
      const chosen = bestTarget || { x: mates[0].x, z: mates[0].z };
      // Neutral hitY=0 so _launchBallCurve auto-selects ground pass (clear lane) or lofted pass (pressured/blocked)!
      gk.plan = buildPlanFromAim({ x: gk.x, z: gk.z }, chosen, 'pass', this.pitch, 0, 0);
      gk.ready = true;
    }
  }

  _aiPlanBallCarrier(bot, ctx) {
    return this.aiBrain ? this.aiBrain.planBallCarrier(this, bot, ctx) : null;
  }

  // ==================== COMPACT MULTIPLAYER SYNC & SOFT RECONCILIATION ====================
  exportTurnStartPacket() {
    return {
      turn: this.turnNumber,
      score: { ...this.score },
      b: [round2(this.ball.x), round2(this.ball.y), round2(this.ball.z), this.ball.ownerId || ''],
      p: this.players.map((p) => {
        const pl = p.plan;
        return [
          p.id,
          round2(p.x),
          round2(p.z),
          round2(p.facing),
          pl ? [pl.action, round2(pl.p2.x), round2(pl.p2.z), round2(pl.hitX || 0), round2(pl.hitY || 0), pl.passSpeed ? round2(pl.passSpeed) : 0] : null,
        ];
      }),
    };
  }

  applyTurnStartPacket(pkt) {
    if (!pkt) return;
    this.turnNumber = pkt.turn;
    this.score = { ...pkt.score };
    this.phase = 'plan';
    this.ball.x = pkt.b[0];
    this.ball.y = pkt.b[1];
    this.ball.z = pkt.b[2];
    this.ball.ownerId = pkt.b[3] || null;
    this.ball.vx = 0;
    this.ball.vy = 0;
    this.ball.vz = 0;
    this.ball.curveActive = false;

    for (const row of pkt.p) {
      const p = this.getPlayer(row[0]);
      if (!p) continue;
      p.x = row[1];
      p.z = row[2];
      p.vx = 0;
      p.vz = 0;
      p.facing = row[3];
      p.curveActive = false;
      p.curveTable = null;
      p.plan = row[4]
        ? buildPlanFromAim(
            { x: p.x, z: p.z },
            { x: row[4][1], z: row[4][2] },
            row[4][0],
            this.pitch,
            row[4][3],
            row[4][4],
            row[4][5] || null
          )
        : null;
    }
    // Launch exact deterministic PUSH! physics locally at 60 FPS!
    this._startPushPhase();
  }

  exportFastCorrection() {
    const ownerIdx = this.ball.ownerId ? this.players.findIndex((p) => p.id === this.ball.ownerId) : -1;
    return {
      pt: round2(this.phaseTimer),
      mc: round2(this.matchClockSec),
      p: this.players.map((p) => [
        round2(p.x),
        round2(p.z),
        round2(p.vx),
        round2(p.vz),
        round2(p.facing),
        round2(p.gkDiveTimer),
        round2(p.gkDiveCooldown),
        round2(p.gkRecoverTimer || 0),
        p.gkDiveDir || 0,
        round2(p.gkJumpTimer || 0),
        p.gkHasBall ? 1 : 0,
        p.gkBallMode || '',
        p.gkDiveMode === 'low_corner_parry' ? 1 : 0,
      ]),
      b: [
        round2(this.ball.x),
        round2(this.ball.y),
        round2(this.ball.z),
        round2(this.ball.vx),
        round2(this.ball.vy),
        round2(this.ball.vz),
        ownerIdx,
        this.ball.curveActive ? 1 : 0,
      ],
    };
  }

  applyFastCorrection(corr, localPlayerId) {
    if (!corr || !corr.p || corr.p.length !== this.players.length) return;
    this.phaseTimer = corr.pt;
    if (corr.mc !== undefined) this.matchClockSec = corr.mc;
    const smooth = 0.22;

    for (let i = 0; i < this.players.length; i++) {
      const p = this.players[i];
      const d = corr.p[i];
      const isLocalGk = p.id === localPlayerId && p.role === 'gk';

      if (isLocalGk) {
        // Preserve zero-lag client-side prediction for own GK; gently pull only on real drift
        const err = Math.abs(d[1] - p.z);
        if (err > 1.8) {
          p.z = d[1];
          p.vz = d[3];
        } else if (err > 0.65) {
          p.z = lerp(p.z, d[1], 0.16);
        }
        p.gkDiveCooldown = d[6];
        continue;
      }

      const distErr = Math.hypot(d[0] - p.x, d[1] - p.z);
      if (distErr >= 2.2) {
        p.x = d[0];
        p.z = d[1];
        p.vx = d[2];
        p.vz = d[3];
        p.facing = d[4];
      } else if (distErr > 0.03) {
        p.x = lerp(p.x, d[0], smooth);
        p.z = lerp(p.z, d[1], smooth);
        p.vx = lerp(p.vx, d[2], smooth);
        p.vz = lerp(p.vz, d[3], smooth);
        p.facing = d[4];
      }
      p.gkDiveTimer = d[5];
      p.gkDiveCooldown = d[6];
      if (d[7] !== undefined) p.gkRecoverTimer = d[7];
      if (d[8] !== undefined) p.gkDiveDir = d[8];
      if (d[9] !== undefined) p.gkJumpTimer = d[9];
      if (d[10] !== undefined) p.gkHasBall = Boolean(d[10]);
      if (d[11] !== undefined) p.gkBallMode = d[11] || null;
      if (d[12] !== undefined) p.gkDiveMode = d[12] ? 'low_corner_parry' : (p.gkDiveMode === 'low_corner_parry' ? null : p.gkDiveMode);
    }

    if (corr.b) {
      const b = corr.b;
      const bErr = Math.hypot(b[0] - this.ball.x, b[1] - this.ball.y, b[2] - this.ball.z);
      if (bErr >= 2.4) {
        this.ball.x = b[0];
        this.ball.y = b[1];
        this.ball.z = b[2];
        this.ball.vx = b[3];
        this.ball.vy = b[4];
        this.ball.vz = b[5];
      } else if (bErr > 0.04) {
        this.ball.x = lerp(this.ball.x, b[0], smooth);
        this.ball.y = lerp(this.ball.y, b[1], smooth);
        this.ball.z = lerp(this.ball.z, b[2], smooth);
        this.ball.vx = lerp(this.ball.vx, b[3], smooth);
        this.ball.vy = lerp(this.ball.vy, b[4], smooth);
        this.ball.vz = lerp(this.ball.vz, b[5], smooth);
      }
      const nextOwner = b[6] >= 0 && this.players[b[6]] ? this.players[b[6]].id : null;
      this.ball.ownerId = nextOwner;
      this.ball.curveActive = Boolean(b[7]);
    }
  }

  exportPhaseSync(events = []) {
    return {
      phase: this.phase,
      phaseTimer: round2(Math.max(0, this.phaseTimer)),
      phaseDuration: this.phaseDuration,
      turn: this.turnNumber,
      matchClockSec: round2(this.matchClockSec),
      half: this.half,
      sidesSwapped: this.sidesSwapped,
      halftimeTriggered: this.halftimeTriggered,
      isKnockout: this.isKnockout,
      realisticRules: this.realisticRules,
      isGoldenGoal: this.isGoldenGoal,
      goldenGoalWon: this.goldenGoalWon,
      blueTeamName: this.blueTeamName,
      redTeamName: this.redTeamName,
      score: { ...this.score },
      lastScorerTeam: this.lastScorerTeam,
      winnerTeam: this.winnerTeam,
      b: [round2(this.ball.x), round2(this.ball.y), round2(this.ball.z), round2(this.ball.vx), round2(this.ball.vy), round2(this.ball.vz), this.ball.ownerId || ''],
      p: this.players.map((p) => [p.id, round2(p.x), round2(p.z), round2(p.facing), p.ready ? 1 : 0]),
      events,
    };
  }

  applyPhaseSync(sync) {
    if (!sync) return;
    this.phase = sync.phase;
    this.phaseTimer = sync.phaseTimer;
    this.phaseDuration = sync.phaseDuration;
    this.turnNumber = sync.turn;
    if (sync.matchClockSec !== undefined) this.matchClockSec = sync.matchClockSec;
    if (sync.half !== undefined) this.half = sync.half;
    if (sync.sidesSwapped !== undefined) this.sidesSwapped = Boolean(sync.sidesSwapped);
    if (sync.halftimeTriggered !== undefined) this.halftimeTriggered = Boolean(sync.halftimeTriggered);
    if (sync.isKnockout !== undefined) this.isKnockout = Boolean(sync.isKnockout);
    if (sync.realisticRules !== undefined) this.realisticRules = Boolean(sync.realisticRules);
    if (sync.isGoldenGoal !== undefined) this.isGoldenGoal = Boolean(sync.isGoldenGoal);
    if (sync.goldenGoalWon !== undefined) this.goldenGoalWon = Boolean(sync.goldenGoalWon);
    if (sync.blueTeamName !== undefined) this.blueTeamName = sync.blueTeamName;
    if (sync.redTeamName !== undefined) this.redTeamName = sync.redTeamName;
    this.score = { ...sync.score };
    this.lastScorerTeam = sync.lastScorerTeam;
    this.winnerTeam = sync.winnerTeam;
    this.ball.x = sync.b[0];
    this.ball.y = sync.b[1];
    this.ball.z = sync.b[2];
    this.ball.vx = sync.b[3];
    this.ball.vy = sync.b[4];
    this.ball.vz = sync.b[5];
    this.ball.ownerId = sync.b[6] || null;
    this.ball.curveActive = false;
    this.ball.trail = [];

    for (const row of sync.p) {
      const p = this.getPlayer(row[0]);
      if (!p) continue;
      p.x = row[1];
      p.z = row[2];
      p.vx = 0;
      p.vz = 0;
      p.facing = row[3];
      p.ready = Boolean(row[4]);
      p.curveActive = false;
      p.curveTable = null;
      if (this.phase !== 'plan') p.plan = null;
    }
  }
}
