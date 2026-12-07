#pragma once

#include "EnvIO.cuh"
#include "Physics/BallArena/Contact.cuh"
#include "Physics/BallArena/Solver.cuh"
#include "Physics/Observations.cuh"
#include "RLConstants.cuh"
#include "State/GameState.cuh"

constexpr float BP_SIDE_X = 4096.f;
constexpr float BP_BACK_Y = 5120.f;
constexpr float BP_CEIL_Z = 2044.f;
constexpr float BP_CORNER_SUM = 8064.f;
constexpr float BP_GOAL_HALF_WIDTH = 900.f;
constexpr float BP_GOAL_HEIGHT = 648.f;
constexpr float BP_R_FLOOR = 256.f;
constexpr float BP_R_CEIL = 512.f;

CARL_D CARL_FI void bpPushContact(
    BallArenaContact* contacts,
    int& count,
    const Vec3& center,
    const Vec3& normal,
    float depth)
{
    if (depth > -BALL_ARENA_CONTACT_BREAK && count < 8)
    {
        contacts[count++] = {
            center - normal * (BALL_COLLISION_RADIUS - depth),
            normal * -BALL_COLLISION_RADIUS,
            normal,
            depth
        };
    }
}

// Register-only analytic Soccar SDF matching floor/walls/ceiling, 45-degree corners,
// floor (R=256) / ceiling (R=512) fillets, and finite goal posts / crossbar.
CARL_D CARL_FI int gatherAnalyticSoccarContacts(
    BallArenaContact* contacts,
    const Vec3& center)
{
    int count = 0;
    const float ax = fabsf(center.x);
    const float ay = fabsf(center.y);
    const float sx = center.x >= 0.f ? 1.f : -1.f;
    const float sy = center.y >= 0.f ? 1.f : -1.f;
    const bool inGoalOpening = (ax < BP_GOAL_HALF_WIDTH) && (center.z < BP_GOAL_HEIGHT);

    const float distSide = BP_SIDE_X - ax;
    const float distBack = inGoalOpening ? 1e6f : (BP_BACK_Y - ay);
    const float distCorner = (BP_CORNER_SUM - (ax + ay)) * SQRT_1_2;

    float wallDist = distSide;
    Vec3 wn = { -sx, 0.f, 0.f };
    if (distBack < wallDist)
    {
        wallDist = distBack;
        wn = { 0.f, -sy, 0.f };
    }
    if (distCorner < wallDist)
    {
        wallDist = distCorner;
        wn = { -sx * SQRT_1_2, -sy * SQRT_1_2, 0.f };
    }

    if (center.z < BP_R_FLOOR && wallDist < BP_R_FLOOR)
    {
        const float u = BP_R_FLOOR - wallDist;
        const float v = BP_R_FLOOR - center.z;
        const float r = sqrtf(u * u + v * v);
        if (r > 1e-4f)
        {
            const Vec3 normal = (wn * u + WORLD_Z * v) * (1.f / r);
            bpPushContact(contacts, count, center, normal, BALL_COLLISION_RADIUS - (BP_R_FLOOR - r));
        }
    }
    else if (center.z > (BP_CEIL_Z - BP_R_CEIL) && wallDist < BP_R_CEIL)
    {
        const float u = BP_R_CEIL - wallDist;
        const float v = center.z - (BP_CEIL_Z - BP_R_CEIL);
        const float r = sqrtf(u * u + v * v);
        if (r > 1e-4f)
        {
            const Vec3 normal = (wn * u - WORLD_Z * v) * (1.f / r);
            bpPushContact(contacts, count, center, normal, BALL_COLLISION_RADIUS - (BP_R_CEIL - r));
        }
    }
    else
    {
        bpPushContact(contacts, count, center, WORLD_Z, BALL_COLLISION_RADIUS - center.z);
        bpPushContact(contacts, count, center, { 0.f, 0.f, -1.f }, BALL_COLLISION_RADIUS - (BP_CEIL_Z - center.z));
        bpPushContact(contacts, count, center, { -sx, 0.f, 0.f }, BALL_COLLISION_RADIUS - distSide);
        if (!inGoalOpening)
        {
            bpPushContact(contacts, count, center, { 0.f, -sy, 0.f }, BALL_COLLISION_RADIUS - distBack);
        }
        bpPushContact(contacts, count, center, { -sx * SQRT_1_2, -sy * SQRT_1_2, 0.f }, BALL_COLLISION_RADIUS - distCorner);
    }

    if (ay > (BP_BACK_Y - BALL_COLLISION_RADIUS - BALL_ARENA_CONTACT_BREAK))
    {
        if (inGoalOpening)
        {
            if (ay <= BP_BACK_Y)
            {
                // Approaching goal mouth from field: closest point on post or crossbar rim at |y| = BP_BACK_Y.
                const float dx = BP_GOAL_HALF_WIDTH - ax;
                const float dz = BP_GOAL_HEIGHT - center.z;
                const Vec3 cp = dx < dz
                    ? Vec3{ sx * BP_GOAL_HALF_WIDTH, sy * BP_BACK_Y, center.z }
                    : Vec3{ center.x, sy * BP_BACK_Y, BP_GOAL_HEIGHT };
                const Vec3 diff = center - cp;
                const float dist = diff.len();
                if (dist > 1e-4f)
                {
                    bpPushContact(contacts, count, center, diff * (1.f / dist), BALL_COLLISION_RADIUS - dist);
                }
            }
            else
            {
                bpPushContact(contacts, count, center, { -sx, 0.f, 0.f }, BALL_COLLISION_RADIUS - (BP_GOAL_HALF_WIDTH - ax));
                bpPushContact(contacts, count, center, { 0.f, 0.f, -1.f }, BALL_COLLISION_RADIUS - (BP_GOAL_HEIGHT - center.z));
            }
        }
        else if (ay > BP_BACK_Y && ax < (BP_GOAL_HALF_WIDTH + BALL_COLLISION_RADIUS + BALL_ARENA_CONTACT_BREAK)
                 && center.z < (BP_GOAL_HEIGHT + BALL_COLLISION_RADIUS + BALL_ARENA_CONTACT_BREAK))
        {
            bpPushContact(contacts, count, center, { -sx, 0.f, 0.f }, BALL_COLLISION_RADIUS - (BP_GOAL_HALF_WIDTH - ax));
            bpPushContact(contacts, count, center, { 0.f, 0.f, -1.f }, BALL_COLLISION_RADIUS - (BP_GOAL_HEIGHT - center.z));
        }
    }

    return count;
}

CARL_D CARL_FI void ballOnlyTick(
    Vec3& posBT,
    Vec3& velBT,
    Vec3& ang)
{
    if (velBT.lenSq() == 0.f && ang.lenSq() == 0.f)
    {
        return;
    }

    const Vec3 pos = posBT * 50.f;
    const float goalThreshold = SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + BALL_RADIUS;
    if (fabsf(pos.y) > goalThreshold)
    {
        velBT = Vec3::zero();
        ang = Vec3::zero();
        return;
    }

    const Vec3 dampedBT = velBT * powf(1.f - BALL_DRAG, PHYS_DT);
    const Vec3 preSolveBT = dampedBT + (WORLD_GRAVITY * .02f) * PHYS_DT;

    const bool interior = fabsf(pos.x) < 3500.f
        && fabsf(pos.y) < 4500.f
        && (fabsf(pos.x) + fabsf(pos.y)) < 7300.f
        && pos.z > 105.f
        && pos.z < 1850.f;

    if (interior)
    {
        velBT = preSolveBT;
        posBT = posBT + velBT * PHYS_DT;
    }
    else
    {
        BallArenaContact contacts[8];
        const int count = gatherAnalyticSoccarContacts(contacts, pos);
        if (count == 0)
        {
            velBT = preSolveBT;
            posBT = posBT + velBT * PHYS_DT;
        }
        else
        {
            const Vec3 velNoExt = dampedBT * 50.f;
            const Vec3 preSolveVel = preSolveBT * 50.f;

            BallArenaSolverBody body = {
                pos,
                preSolveVel,
                velNoExt,
                ang,
                Vec3::zero(),
                Vec3::zero(),
                Vec3::zero(),
                Vec3::zero()
            };

            solveBallArenaContacts(body, contacts, count, false);

            velBT = (body.vel - preSolveVel).lenSq() == 0.f ? preSolveBT : body.vel * .02f;
            posBT = posBT + (body.pushVel * .02f) * PHYS_DT + velBT * PHYS_DT;
            ang = body.ang;
        }
    }

    const float maxVelBT = BALL_MAX_SPEED * .02f;
    const float velSq = velBT.lenSq();
    if (velSq > maxVelBT * maxVelBT)
    {
        velBT = velBT * (maxVelBT * rsqrtf(velSq));
    }

    const float angSq = ang.lenSq();
    if (angSq > BALL_MAX_ANG_SPEED * BALL_MAX_ANG_SPEED)
    {
        ang = ang * (BALL_MAX_ANG_SPEED * rsqrtf(angSq));
    }
}

__global__ void ballPredDirectKernel(
    GameState* __restrict__ state,
    Vec3* __restrict__ predPosBT,
    Vec3* __restrict__ predVelBT,
    int frameskip,
    const bool* __restrict__ activeMask)
{
    const int simIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (simIdx >= state->nSim) return;
    if (activeMask && !activeMask[simIdx]) return;

    const Vec3 pos = Vec3::ldg(state->ball.pos[simIdx]);
    const Vec3 vel = Vec3::ldg(state->ball.vel[simIdx]);
    const Vec3 ang = Vec3::ldg(state->ball.ang[simIdx]);

    const bool intValid = state->ball.integrationValid[simIdx] != 0;
    Vec3 pBT = intValid && (pos - state->ball.exportedPos[simIdx]).lenSq() == 0.f
        ? state->ball.integrationPos[simIdx]
        : pos * .02f;
    Vec3 vBT = intValid && (vel - state->ball.exportedVel[simIdx]).lenSq() == 0.f
        ? state->ball.integrationVel[simIdx]
        : vel * .02f;
    Vec3 a = ang;

    const int steps[BALL_PRED_COUNT] = { 4, 8, 15, 30, 52 };
    const int base = simIdx * BALL_PRED_COUNT;
    int nextOut = 0;

    for (int step = 1; step <= 52; step++)
    {
        for (int t = 0; t < frameskip; t++)
        {
            ballOnlyTick(pBT, vBT, a);
        }
        if (step == steps[nextOut])
        {
            predPosBT[base + nextOut] = pBT;
            predVelBT[base + nextOut] = vBT;
            nextOut++;
        }
    }
}

__global__ void packBallPredKernel(
    GameState* __restrict__ state,
    const Vec3* __restrict__ predPosBT,
    const Vec3* __restrict__ predVelBT,
    float* __restrict__ out,
    int nSim,
    int nCars,
    bool invertOrange,
    bool normalize,
    const bool* __restrict__ activeMask)
{
    const int agentIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agentIdx >= nSim * nCars) return;

    const int simIdx = agentIdx / nCars;
    if (activeMask && !activeMask[simIdx]) return;

    const int observerIdx = agentIdx % nCars;
    const bool invert = invertOrange && (observerIdx >= state->nBlue);
    const int base = simIdx * BALL_PRED_COUNT;
    float* dst = out + agentIdx * BALL_PRED_DIM;

    for (int k = 0; k < BALL_PRED_COUNT; k++)
    {
        const Vec3 p = observationVector(predPosBT[base + k] * 50.f, invert);
        const Vec3 v = observationVector(predVelBT[base + k] * 50.f, invert);
        if (normalize)
        {
            dst[k * 6 + 0] = p.x / OBS_POSITION_SCALE.x;
            dst[k * 6 + 1] = p.y / OBS_POSITION_SCALE.y;
            dst[k * 6 + 2] = p.z / OBS_POSITION_SCALE.z;
            dst[k * 6 + 3] = v.x / BALL_MAX_SPEED;
            dst[k * 6 + 4] = v.y / BALL_MAX_SPEED;
            dst[k * 6 + 5] = v.z / BALL_MAX_SPEED;
        }
        else
        {
            dst[k * 6 + 0] = p.x;
            dst[k * 6 + 1] = p.y;
            dst[k * 6 + 2] = p.z;
            dst[k * 6 + 3] = v.x;
            dst[k * 6 + 4] = v.y;
            dst[k * 6 + 5] = v.z;
        }
    }
}
