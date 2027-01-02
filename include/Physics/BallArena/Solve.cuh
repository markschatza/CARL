#pragma once

#include "Arena/ArenaMesh.cuh"
#include "Physics/BallArena/Contact.cuh"
#include "Physics/BallArena/Solver.cuh"
#include "Physics/CarBall/Solve.cuh"
#include "Physics/Goals.cuh"
#include "State/Events.cuh"
#include "State/GameState.cuh"

// Arena contacts are solved before car-ball contacts, so the most recent hit
// relevant to this solve is from the preceding physics tick.
CARL_D CARL_FI bool ballHitOnPreviousTick(int hitTick, int tick)
{
    return hitTick >= 0 && tick > 0 && hitTick == tick - 1;
}

CARL_D CARL_NI Vec3 finishBallArenaContacts4(
    GameState* state,
    int ballIdx,
    BallArenaSolverBody& body,
    const BallArenaContact* contacts,
    int count)
{
    bool ballWasHit = false;
    const int carBase = ballIdx * state->nCars;

    for (int carOffset = 0; carOffset < state->nCars; carOffset++)
    {
        const int hitTick = __ldg(&state->cars.ballHitTick[carBase + carOffset]);
        ballWasHit |= ballHitOnPreviousTick(hitTick, state->laneTick(ballIdx));
    }

    solveBallArenaContacts<4>(body, contacts, count, ballWasHit, state->ballInvInertia());

    state->ball.vel[ballIdx] = body.vel;
    state->ball.ang[ballIdx] = body.ang;

    return body.pushVel;
}

CARL_D CARL_NI Vec3 solveBallArenaNativeSlow(
    GameState* state,
    ArenaMesh* arena,
    int ballIdx,
    const Vec3& preSolveVel,
    const Vec3& velNoExt,
    bool sleeping,
    EventBuffer events,
    int* outCount = nullptr)
{
    BallArenaSolverBody body = {
        state->ball.pos[ballIdx],
        preSolveVel,
        velNoExt,
        state->ball.ang[ballIdx],
        Vec3::zero(),
        Vec3::zero(),
        Vec3::zero(),
        Vec3::zero()
    };

    BallArenaContact contacts[MAX_BALL_ARENA_CONTACTS];
    const int count = gatherBallArenaContacts(contacts, body.pos, arena);
    if (outCount) *outCount = count;

    if (events.enabled())
    {
        int surfaces = 0;

        for (int i = 0; i < count; i++)
        {
            const Vec3 normal = contacts[i].normal.norm();
            surfaces |= arenaSurface(normal);
        }

        events.ballSurface(ballIdx, surfaces);
    }

    if (sleeping) return Vec3::zero();

    if (count == 0)
    {
        state->ball.vel[ballIdx] = preSolveVel;
        return Vec3::zero();
    }

    bool ballWasHit = false;
    const int carBase = ballIdx * state->nCars;

    for (int carOffset = 0; carOffset < state->nCars; carOffset++)
    {
        const int hitTick = __ldg(&state->cars.ballHitTick[carBase + carOffset]);
        ballWasHit |= ballHitOnPreviousTick(hitTick, state->laneTick(ballIdx));
    }

    solveBallArenaContacts<MAX_BALL_ARENA_CONTACTS>(
        body, contacts, count, ballWasHit, state->ballInvInertia());

    state->ball.vel[ballIdx] = body.vel;
    state->ball.ang[ballIdx] = body.ang;

    return body.pushVel;
}

CARL_D CARL_NI Vec3 solveBallArenaHoopsFlatPlane(
    GameState* state,
    int ballIdx,
    const Vec3& pos,
    const Vec3& preSolveVel,
    const Vec3& velNoExt,
    bool sleeping,
    EventBuffer events,
    int* outCount = nullptr)
{
    BallArenaContact contacts[1];
    const int count = gatherHoopsFlatPlaneContact(contacts, pos);
    if (outCount) *outCount = count;

    if (events.enabled())
    {
        int surfaces = 0;
        for (int i = 0; i < count; i++)
        {
            surfaces |= arenaSurface(contacts[i].normal);
        }
        events.ballSurface(ballIdx, surfaces);
    }

    if (sleeping) return Vec3::zero();

    if (count == 0)
    {
        state->ball.vel[ballIdx] = preSolveVel;
        return Vec3::zero();
    }

    BallArenaSolverBody body = {
        pos,
        preSolveVel,
        velNoExt,
        state->ball.ang[ballIdx],
        Vec3::zero(),
        Vec3::zero(),
        Vec3::zero(),
        Vec3::zero()
    };

    bool ballWasHit = false;
    const int carBase = ballIdx * state->nCars;
    for (int carOffset = 0; carOffset < state->nCars; carOffset++)
    {
        const int hitTick = __ldg(&state->cars.ballHitTick[carBase + carOffset]);
        ballWasHit |= ballHitOnPreviousTick(hitTick, state->laneTick(ballIdx));
    }

    solveBallArenaContacts<1>(body, contacts, count, ballWasHit, HOOPS_BALL_INV_INERTIA);

    state->ball.vel[ballIdx] = body.vel;
    state->ball.ang[ballIdx] = body.ang;

    return body.pushVel;
}

template <bool NativeMetadata>
CARL_D CARL_FI Vec3 solveBallArenaImpl(
    GameState* state,
    ArenaMesh* arena,
    int ballIdx,
    const Vec3& preSolveVel,
    const Vec3& velNoExt,
    bool sleeping,
    EventBuffer events = {},
    Workspace* space = nullptr,
    int* outCount = nullptr)
{
    if (outCount) *outCount = 0;
    if constexpr (NativeMetadata)
    {
        if (state->isHoops())
        {
            const Vec3 p = state->ball.pos[ballIdx];
            if (hoopsBallInFreeFlight(p))
            {
                if (events.enabled()) events.ballSurface(ballIdx, 0);
                if (!sleeping) state->ball.vel[ballIdx] = preSolveVel;
                return Vec3::zero();
            }
            const bool clearOfWalls = fabsf(p.x) < 2865.f && fabsf(p.y) < 3480.f;
            if (clearOfWalls && (hoopsBallInMeshFreeInterior(p) || hoopsBallCellEmpty(p, arena)))
            {
                if (p.z > 105.f && p.z < 1715.f)
                {
                    if (events.enabled()) events.ballSurface(ballIdx, 0);
                    if (!sleeping) state->ball.vel[ballIdx] = preSolveVel;
                    return Vec3::zero();
                }
                return solveBallArenaHoopsFlatPlane(
                    state, ballIdx, p, preSolveVel, velNoExt, sleeping, events, outCount);
            }
            return solveBallArenaNativeSlow(
                state, arena, ballIdx, preSolveVel, velNoExt, sleeping, events, outCount);
        }
        return solveBallArenaNativeSlow(
            state, arena, ballIdx, preSolveVel, velNoExt, sleeping, events, outCount);
    }
    else
    {
        const Vec3 ballPos = state->ball.pos[ballIdx];
        BallArenaContact contacts[4];
        const int count = space
            ? gatherPrecomputedBallArenaContacts(contacts, ballPos, ballIdx, space, arena)
            : gatherDefaultBallArenaContacts(contacts, ballPos, arena);
        if (outCount) *outCount = count;

        if (events.enabled())
        {
            int surfaces = 0;

            for (int i = 0; i < count; i++)
            {
                const Vec3 normal = contacts[i].normal.norm();
                surfaces |= arenaSurface(normal);
            }

            events.ballSurface(ballIdx, surfaces);
        }

        if (sleeping) return Vec3::zero();

        if (count == 0)
        {
            state->ball.vel[ballIdx] = preSolveVel;
            return Vec3::zero();
        }

        BallArenaSolverBody body = {
            ballPos,
            preSolveVel,
            velNoExt,
            state->ball.ang[ballIdx],
            Vec3::zero(),
            Vec3::zero(),
            Vec3::zero(),
            Vec3::zero()
        };

        return finishBallArenaContacts4(state, ballIdx, body, contacts, count);
    }
}

CARL_D CARL_FI Vec3 solveBallArena(
    GameState* state,
    ArenaMesh* arena,
    int ballIdx,
    const Vec3& preSolveVel,
    const Vec3& velNoExt,
    bool sleeping,
    EventBuffer events = {})
{
    return arena->hasNativeMetadata
        ? solveBallArenaImpl<true>(
            state, arena, ballIdx, preSolveVel, velNoExt, sleeping, events)
        : solveBallArenaImpl<false>(
            state, arena, ballIdx, preSolveVel, velNoExt, sleeping, events);
}

// Coupled PGS solver for 50/50 multi-car hits and car-ball-wall pinches.
// All per-contact scratch lives in Workspace to keep thread-local stack near zero
// (avoiding ROCm/HIP AQL scratch-ring stalls inside HIP graphs).
template <bool NativeMetadata>
CARL_D CARL_NI Vec3 solveCoupledBallContacts(
    GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    int simIdx,
    const Vec3& ballPos,
    const Vec3& preSolveVel,
    const Vec3& velNoExt,
    const Vec3& preSolveAng,
    const int* __restrict__ carIndices,
    const BallCarContact* __restrict__ carContacts,
    int nCarContacts,
    bool hasArenaContact,
    BallTouchBuffer touches,
    EventBuffer events,
    Workspace* __restrict__ space)
{
    static_assert(sizeof(BallArenaContact) <= 6 * sizeof(float4), "coupledArenaBuf contacts");
    static_assert(sizeof(BallArenaSolverRow) <= 4 * sizeof(float4), "coupledArenaBuf split");
    static_assert(sizeof(BallCarContact) <= 4 * sizeof(float4), "coupledCarBuf contacts");
    static_assert(sizeof(BallCarConstraint) <= 12 * sizeof(float4), "coupledCarBuf cons");

    const int ballIdx = simIdx;
    const float ballRadius = state->ballRadius();
    const float ballInvInertia = state->ballInvInertia();
    const float ballSpeedBefore = preSolveVel.len();

    float4* const arenaRaw = space->coupledArenaBuf.ptr + simIdx * (MAX_COUPLED_ARENA * 10);
    BallArenaContact* const arenaContacts = reinterpret_cast<BallArenaContact*>(arenaRaw);
    BallArenaSolverRow* const aSplit = reinterpret_cast<BallArenaSolverRow*>(arenaRaw + MAX_COUPLED_ARENA * 6);

    float4* const carRaw = space->coupledCarBuf.ptr + simIdx * (MAX_COUPLED_CARS * 16);
    BallCarConstraint* const cCons = reinterpret_cast<BallCarConstraint*>(carRaw + MAX_COUPLED_CARS * 4);

    Vec3* const vecRaw = space->coupledCarVecs.ptr + simIdx * (MAX_COUPLED_CARS * 5);
    Vec3* const cVel = vecRaw;
    Vec3* const cAng = vecRaw + MAX_COUPLED_CARS;
    Vec3* const cPreVel = vecRaw + MAX_COUPLED_CARS * 2;
    Vec3* const cPushVel = vecRaw + MAX_COUPLED_CARS * 3;
    Vec3* const cTurnVel = vecRaw + MAX_COUPLED_CARS * 4;

    float* const scRaw = space->coupledCarScalars.ptr + simIdx * (MAX_COUPLED_CARS * 3);
    float* const cRhsPen = scRaw;
    float* const cAppliedPush = scRaw + MAX_COUPLED_CARS;
    float* const cNewTouch = scRaw + MAX_COUPLED_CARS * 2;

    int aCount = 0;

    BallArenaSolverBody aBody = {
        ballPos, preSolveVel, velNoExt, preSolveAng,
        Vec3::zero(), Vec3::zero(), Vec3::zero(), Vec3::zero()
    };

    BallArenaSolverRow aNormRow{};
    BallArenaSolverRow aFricRow{};
    if (hasArenaContact)
    {
        if constexpr (NativeMetadata)
        {
            if (state->isHoops()
                && fabsf(ballPos.x) < 2865.f && fabsf(ballPos.y) < 3480.f
                && (hoopsBallInMeshFreeInterior(ballPos) || hoopsBallCellEmpty(ballPos, arena)))
            {
                aCount = gatherHoopsFlatPlaneContact(arenaContacts, ballPos);
            }
            else
            {
                BallArenaContact tmp[MAX_BALL_ARENA_CONTACTS];
                const int n = gatherBallArenaContacts(tmp, ballPos, arena);
                aCount = n < MAX_COUPLED_ARENA ? n : MAX_COUPLED_ARENA;
                for (int i = 0; i < aCount; i++) arenaContacts[i] = tmp[i];
            }
        }
        else
        {
            aCount = gatherPrecomputedBallArenaContacts(arenaContacts, ballPos, ballIdx, space, arena);
        }

        if (aCount > 0)
        {
            Vec3 totalNormal = Vec3::zero();
            float totalRadius = 0.f;
            for (int i = 0; i < aCount; i++)
            {
                const Vec3 relPos = arenaContacts[i].relPos;
                aSplit[i] = makeBallArenaNormalRow(aBody, arenaContacts[i], relPos, true, ballInvInertia);
                totalNormal = totalNormal + arenaContacts[i].normal;
                totalRadius += sqrtf(relPos.lenSq());
            }

            BallArenaContact avgArena = arenaContacts[0];
            if (aCount > 1)
            {
                avgArena = BallArenaContact{};
                avgArena.normal = totalNormal * (1.f / aCount);
                avgArena.relPos = avgArena.normal * (-totalRadius / aCount);
                avgArena.depth = -totalRadius / aCount;
            }
            aNormRow = makeBallArenaNormalRow(aBody, avgArena, avgArena.relPos, false, ballInvInertia);
            aFricRow = makeBallArenaFrictionRow(aBody, avgArena, avgArena.relPos, ballInvInertia);
        }
    }

    const int nCarsC = nCarContacts < MAX_COUPLED_CARS ? nCarContacts : MAX_COUPLED_CARS;

    for (int k = 0; k < nCarsC; k++)
    {
        const int carIdx = carIndices[k];
        const CarHitboxParams hb = state->carHitbox(carIdx);
        const BallCarBody body = loadBallCarBody(state, carIdx, hb);
        cVel[k] = body.vel;
        cAng[k] = body.ang;
        cPreVel[k] = body.vel;
        cPushVel[k] = Vec3::zero();
        cTurnVel[k] = Vec3::zero();
        cAppliedPush[k] = 0.f;
        const BallCarConstraint con = makeBallCarConstraint(
            body, preSolveVel, preSolveAng, carContacts[k], ballRadius, ballInvInertia);
        cCons[k] = con;
        const float pen = carContacts[k].depth - CAR_SOLVER_LINEAR_SLOP;
        cRhsPen[k] = pen > 0.f ? (pen * CAR_CONTACT_ERP / PHYS_DT * con.normal.jacInv) : 0.f;
        cNewTouch[k] = ((touches.enabled() || events.enabled())
            && __ldg(&state->cars.ballContactTick[carIdx]) < state->laneTick(ballIdx) - 1) ? 1.f : 0.f;
    }

    Vec3 ballVel = preSolveVel;
    Vec3 ballAng = preSolveAng;

    for (int iter = 0; iter < CAR_SOLVER_ITERS; iter++)
    {
        if (aCount > 0)
        {
            aBody.deltaVel = ballVel - preSolveVel;
            aBody.deltaAng = ballAng - preSolveAng;
            resolveBallArenaNormal(aBody, aNormRow, ballInvInertia);
            const float maxImp = BALL_WORLD_FRICTION * aNormRow.applied;
            if (maxImp > 0.f)
            {
                resolveBallArenaFriction(aBody, aFricRow, maxImp, ballInvInertia);
            }
            ballVel = preSolveVel + aBody.deltaVel;
            ballAng = preSolveAng + aBody.deltaAng;
        }

        for (int k = 0; k < nCarsC; k++)
        {
            BallCarBody body{};
            body.vel = cVel[k];
            body.ang = cAng[k];
            BallCarConstraint& con = cCons[k];

            BallCarRow& normal = con.normal;
            const float relNormal = ballCarRowVelocity(
                normal, ballVel, ballAng, body, con.ballOffset, con.carOffset);
            const float normalImpulse = solveLowerImpulse(
                con.restitution * normal.jacInv,
                0.f, normal.jacInv, relNormal,
                0.f, normal.applied);
            applyBallCarRow(ballVel, ballAng, body, normal, normalImpulse, ballInvInertia);

            BallCarRow& friction = con.friction;
            const float relTangent = ballCarRowVelocity(
                friction, ballVel, ballAng, body, con.ballOffset, con.carOffset);
            const float maxFriction = CAR_BALL_FRICTION * normal.applied;
            const float frictionImpulse = solveImpulse(
                0.f, 0.f, friction.jacInv,
                relTangent, -maxFriction,
                maxFriction, friction.applied);
            applyBallCarRow(ballVel, ballAng, body, friction, frictionImpulse, ballInvInertia);

            cVel[k] = body.vel;
            cAng[k] = body.ang;
        }
    }

    if (aCount > 0)
    {
        aBody.vel = ballVel;
        aBody.ang = ballAng;
        clampBallArenaVelocity(aBody);
        ballVel = aBody.vel;
        ballAng = aBody.ang;
    }

    state->ball.pos[ballIdx] = ballPos;
    state->ball.vel[ballIdx] = ballVel;
    state->ball.ang[ballIdx] = ballAng;

    for (int k = 0; k < nCarsC; k++)
    {
        const int carIdx = carIndices[k];
        state->cars.vel[carIdx] = cVel[k];
        state->cars.ang[carIdx] = cAng[k];
    }

    // Coupled split-impulse pass: solve arena and car-ball penetration together
    aBody.pushVel = Vec3::zero();
    aBody.pushAng = Vec3::zero();

    for (int iter = 0; iter < CAR_SOLVER_ITERS; iter++)
    {
        for (int i = 0; i < aCount; i++)
        {
            resolveBallArenaSplit(aBody, aSplit[i], ballInvInertia);
        }
        for (int k = 0; k < nCarsC; k++)
        {
            if (cRhsPen[k] <= 0.f) continue;
            const BallCarConstraint& con = cCons[k];
            const BallCarRow& normal = con.normal;
            const Vec3 ballPtPush = aBody.pushVel + aBody.pushAng.cross(con.ballOffset);
            const Vec3 carPtPush = cPushVel[k] + cTurnVel[k].cross(con.carOffset);
            const float relPush = normal.axis.dot(ballPtPush - carPtPush);
            const float pushImp = solveLowerImpulse(
                cRhsPen[k], 0.f, normal.jacInv, relPush, 0.f, cAppliedPush[k]);
            aBody.pushVel = aBody.pushVel + normal.axis * (pushImp * BALL_INV_MASS);
            aBody.pushAng = aBody.pushAng + normal.ballTorque * (pushImp * ballInvInertia);
            cPushVel[k] = cPushVel[k] - normal.axis * (pushImp * CAR_INV_MASS);
            cTurnVel[k] = cTurnVel[k] - normal.carAngular * pushImp;
        }
    }

    for (int k = 0; k < nCarsC; k++)
    {
        const int carIdx = carIndices[k];
        const CarHitboxParams hb = state->carHitbox(carIdx);
        const Vec3 origCarPos = state->cars.pos[carIdx];
        const Quat origCarRot = state->cars.rot[carIdx];
        const Vec3 carPos = origCarPos + cPushVel[k] * PHYS_DT;
        state->cars.pos[carIdx] = carPos;
        const Quat carRot = integrateQuat(
            origCarRot,
            cTurnVel[k] * CAR_SPLIT_IMPULSE_TURN_ERP);
        state->cars.rot[carIdx] = carRot;
        state->cars.cen[carIdx] = carPos + carRot.toWorld(hb.offsets);

        applyBallCarExtraImpulse(
            state, ballIdx, carIdx, ballPos, origCarPos,
            cPreVel[k], origCarRot, preSolveVel);

        if (cNewTouch[k] > 0.f)
        {
            events.car(carIdx, EVENT_BALL_TOUCH);
            events.ball(ballIdx, EVENT_BALL_TOUCH);
            const Vec3 localNormal = carRot.toLocal(carContacts[k].normal);
            touches.record(carIdx, ballCarSurface(localNormal), ballSpeedBefore);
        }
    }

    return aBody.pushVel;
}

// Solve ball collisions and integrate the result for one sim
template <bool NativeMetadata = false>
CARL_D CARL_FI void solveBallForSimImpl(
    GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    int simIdx,
    BallTouchBuffer touches = {},
    EventBuffer events = {},
    Workspace* __restrict__ space = nullptr)
{
    const int ballIdx = simIdx;
    Vec3 ballVel = state->ball.vel[ballIdx];
    const Vec3 ballAng = state->ball.ang[ballIdx];
    bool sleeping = ballVel.lenSq() == 0.f && ballAng.lenSq() == 0.f;

    auto& ball = state->ball;
    const Vec3 exportedPos = ball.pos[ballIdx];

    if (state->isHoops())
    {
        if (sleeping && exportedPos.x == 0.f && exportedPos.y == 0.f)
        {
            const int waitTicks = ball.hoopsLaunchTicks[ballIdx];
            if (waitTicks >= HOOPS_BALL_LAUNCH_TICKS)
            {
                ballVel = { 0.f, 0.f, HOOPS_BALL_LAUNCH_VEL_Z };
                ball.vel[ballIdx] = ballVel;
                ball.integrationValid[ballIdx] = 0;
                ball.hoopsLaunchTicks[ballIdx] = 0;
                sleeping = false;
            }
            else
            {
                ball.hoopsLaunchTicks[ballIdx] = waitTicks + 1;
            }
        }
        else
        {
            ball.hoopsLaunchTicks[ballIdx] = 0;
        }
    }

    if (events.enabled())
    {
        events.ballSpeedBefore[simIdx] = ballVel.len();
    }

    const bool valid = ball.integrationValid[ballIdx] != 0;

    // Reuse native-unit state unless an external caller changed the exported state
    Vec3 posBT = valid && (exportedPos - ball.exportedPos[ballIdx]).lenSq() == 0.f
        ? ball.integrationPos[ballIdx]
        : exportedPos * .02f;
    Vec3 velBT = valid && (ballVel - ball.exportedVel[ballIdx]).lenSq() == 0.f
        ? ball.integrationVel[ballIdx]
        : ballVel * .02f;

    // Apply exponential drag followed by gravity
    const Vec3 dampedBT = sleeping ? velBT : velBT * powf(1.f - BALL_DRAG, PHYS_DT);
    const Vec3 preSolveBT = sleeping ? velBT : dampedBT + (WORLD_GRAVITY * .02f) * PHYS_DT;
    const Vec3 velNoExt = dampedBT * 50.f;
    const Vec3 preSolveVel = preSolveBT * 50.f;

    Vec3 pushVel = Vec3::zero();
    int arenaCount = 0;

    if (!sleeping || events.enabled())
    {
        pushVel = solveBallArenaImpl<NativeMetadata>(
            state, arena, ballIdx, preSolveVel, velNoExt, sleeping, events, space, &arenaCount);
    }

    // Gather contacting cars against pre-solve ball pose; defer coupled 50/50s and
    // wall pinches to ballSolveCoupledKernel so this hot kernel keeps a tiny stack frame.
    const int nCars = state->nCars;
    const int carBase = simIdx * nCars;
    const float ballRadius = state->ballRadius();
    const float contactBreak = state->carBallContactBreak();
    int firstHitCar = -1;
    int nCarHits = 0;

    for (int carOffset = 0; carOffset < nCars; carOffset++)
    {
        const int carIdx = carBase + carOffset;
        if (__ldg(&state->cars.isDemoed[carIdx])) continue;

        const CarHitboxParams hb = state->carHitbox(carIdx);
        const float maxDist = ballRadius + hb.solverHalfExLen;
        const Vec3 carCen = state->cars.cen[carIdx];
        if ((exportedPos - carCen).lenSq() > maxDist * maxDist) continue;

        const BallCarContact contact = sphereOBBContact(
            exportedPos, carCen, state->cars.rot[carIdx], ballRadius, contactBreak,
            hb.coreHalfEx, hb.shapeMargin);
        if (!contact.hit) continue;

        if (nCarHits == 0) firstHitCar = carIdx;
        nCarHits++;
    }

    if (nCarHits >= 2 || (nCarHits == 1 && !sleeping && arenaCount > 0))
    {
        if (space != nullptr)
        {
            state->ball.vel[ballIdx] = ballVel;
            state->ball.ang[ballIdx] = ballAng;
            space->coupledBallMask[simIdx] = (!sleeping && arenaCount > 0) ? 2 : 1;
            return;
        }
        solveBallCarForSim(state, simIdx, preSolveVel, touches, events);
    }
    else
    {
        if (space != nullptr) space->coupledBallMask[simIdx] = 0;
        if (nCarHits == 1)
        {
            solveBallCarPair(state, ballIdx, firstHitCar, preSolveVel, touches, events);
        }
    }

    // Integrate position after all collision solves
    const Vec3 correctedPos = ball.pos[ballIdx];

    if ((correctedPos - exportedPos).lenSq() != 0.f)
    {
        posBT = correctedPos * .02f;
    }

    const Vec3 finalVel = ball.vel[ballIdx];
    velBT = (finalVel - preSolveVel).lenSq() == 0.f ? preSolveBT : finalVel * .02f;
    posBT = posBT + (pushVel * .02f) * PHYS_DT;
    posBT = posBT + velBT * PHYS_DT;

    const Vec3 ballPos = posBT * 50.f;

    state->ball.pos[ballIdx] = ballPos;
    ball.integrationPos[ballIdx] = posBT;
    ball.integrationVel[ballIdx] = velBT;
    ball.exportedPos[ballIdx] = ballPos;
    ball.exportedVel[ballIdx] = finalVel;
    ball.integrationValid[ballIdx] = 1;

    detectGoal(state, simIdx, ballPos, events);
}

template <bool NativeMetadata = false>
CARL_D CARL_NI void solveBallCoupledForSimImpl(
    GameState* __restrict__ state,
    Workspace* __restrict__ space,
    ArenaMesh* __restrict__ arena,
    int simIdx,
    BallTouchBuffer touches = {},
    EventBuffer events = {})
{
    const uint8_t mask = space->coupledBallMask[simIdx];
    if (!mask) return;
    space->coupledBallMask[simIdx] = 0;
    const bool hasArena = (mask & 2) != 0;

    const int ballIdx = simIdx;
    auto& ball = state->ball;
    const Vec3 exportedPos = ball.pos[ballIdx];
    const Vec3 ballVel = ball.vel[ballIdx];
    const Vec3 ballAng = ball.ang[ballIdx];
    const bool sleeping = ballVel.lenSq() == 0.f && ballAng.lenSq() == 0.f;
    const bool valid = ball.integrationValid[ballIdx] != 0;

    Vec3 posBT = valid && (exportedPos - ball.exportedPos[ballIdx]).lenSq() == 0.f
        ? ball.integrationPos[ballIdx]
        : exportedPos * .02f;
    Vec3 velBT = valid && (ballVel - ball.exportedVel[ballIdx]).lenSq() == 0.f
        ? ball.integrationVel[ballIdx]
        : ballVel * .02f;

    const Vec3 dampedBT = sleeping ? velBT : velBT * powf(1.f - BALL_DRAG, PHYS_DT);
    const Vec3 preSolveBT = sleeping ? velBT : dampedBT + (WORLD_GRAVITY * .02f) * PHYS_DT;
    const Vec3 velNoExt = dampedBT * 50.f;
    const Vec3 preSolveVel = preSolveBT * 50.f;

    const int nCars = state->nCars;
    const int carBase = simIdx * nCars;
    const float ballRadius = state->ballRadius();
    const float contactBreak = state->carBallContactBreak();
    int* const hitCars = space->coupledCarIdx.ptr + simIdx * MAX_COUPLED_CARS;
    BallCarContact* const hitContacts = reinterpret_cast<BallCarContact*>(
        space->coupledCarBuf.ptr + simIdx * (MAX_COUPLED_CARS * 16));
    int nCarHits = 0;

    for (int carOffset = 0; carOffset < nCars; carOffset++)
    {
        const int carIdx = carBase + carOffset;
        if (__ldg(&state->cars.isDemoed[carIdx])) continue;

        const CarHitboxParams hb = state->carHitbox(carIdx);
        const float maxDist = ballRadius + hb.solverHalfExLen;
        const Vec3 carCen = state->cars.cen[carIdx];
        if ((exportedPos - carCen).lenSq() > maxDist * maxDist) continue;

        const BallCarContact contact = sphereOBBContact(
            exportedPos, carCen, state->cars.rot[carIdx], ballRadius, contactBreak,
            hb.coreHalfEx, hb.shapeMargin);
        if (!contact.hit) continue;

        if (nCarHits < MAX_COUPLED_CARS)
        {
            hitCars[nCarHits] = carIdx;
            hitContacts[nCarHits] = contact;
            nCarHits++;
        }
    }

    const Vec3 pushVel = solveCoupledBallContacts<NativeMetadata>(
        state, arena, simIdx, exportedPos, preSolveVel, velNoExt, ballAng,
        hitCars, hitContacts, nCarHits, hasArena, touches, events, space);

    const Vec3 correctedPos = ball.pos[ballIdx];
    if ((correctedPos - exportedPos).lenSq() != 0.f)
    {
        posBT = correctedPos * .02f;
    }

    const Vec3 finalVel = ball.vel[ballIdx];
    velBT = (finalVel - preSolveVel).lenSq() == 0.f ? preSolveBT : finalVel * .02f;
    posBT = posBT + (pushVel * .02f) * PHYS_DT;
    posBT = posBT + velBT * PHYS_DT;

    const Vec3 ballPos = posBT * 50.f;

    state->ball.pos[ballIdx] = ballPos;
    ball.integrationPos[ballIdx] = posBT;
    ball.integrationVel[ballIdx] = velBT;
    ball.exportedPos[ballIdx] = ballPos;
    ball.exportedVel[ballIdx] = finalVel;
    ball.integrationValid[ballIdx] = 1;

    detectGoal(state, simIdx, ballPos, events);
}

CARL_D CARL_FI void solveBallForSim(
    GameState* __restrict__ state,
    ArenaMesh* __restrict__ arena,
    int simIdx,
    BallTouchBuffer touches = {},
    EventBuffer events = {})
{
    if (arena->hasNativeMetadata)
    {
        solveBallForSimImpl<true>(state, arena, simIdx, touches, events);
    }
    else
    {
        solveBallForSimImpl<false>(state, arena, simIdx, touches, events);
    }
}
