#pragma once

#include "Physics/BallArena/Contact.cuh"
#include "Physics/Collision/Solver.cuh"
#include "RLConstants.cuh"

struct BallArenaSolverBody
{
    Vec3 pos;
    Vec3 vel;
    Vec3 velNoExt;
    Vec3 ang;
    Vec3 deltaVel;
    Vec3 deltaAng;
    Vec3 pushVel;
    Vec3 pushAng;
};

struct BallArenaSolverRow
{
    Vec3 axis;
    Vec3 relCross;
    float jacInv;
    float rhs;
    float rhsPen;
    float applied;
    float appliedPush;
    float lower;
    float upper;
};

struct BallArenaSolverContact
{
    BallArenaSolverRow normal;
    BallArenaSolverRow friction;
};

CARL_D CARL_FI float ballArenaRowVelocity(
    const BallArenaSolverRow& row,
    const Vec3& linear,
    const Vec3& angular)
{
    return row.axis.dot(linear) + row.relCross.dot(angular);
}

CARL_D CARL_FI BallArenaSolverRow makeBallArenaAxisRow(
    const Vec3& axis,
    const Vec3& relPos,
    float ballInvInertia = BALL_INV_INERTIA)
{
    BallArenaSolverRow row{};
    row.axis = axis;
    row.relCross = relPos.cross(axis);

    const float denom = BALL_INV_MASS
        + ballInvInertia * row.relCross.lenSq();
        
    row.jacInv = 1.f / fmaxf(denom, 1e-8f);
    row.upper = 1e10f;

    return row;
}

CARL_D CARL_FI BallArenaSolverRow makeBallArenaNormalRow(
    const BallArenaSolverBody& body,
    const BallArenaContact& contact,
    const Vec3& relPos,
    bool splitCorrection,
    float ballInvInertia = BALL_INV_INERTIA)
{
    BallArenaSolverRow row = makeBallArenaAxisRow(contact.normal, relPos, ballInvInertia);

    const float relVel = ballArenaRowVelocity(row, body.vel, body.ang);
    const float restitutionVel = ballArenaRowVelocity(
        row, body.velNoExt, body.ang);

    float bounce = fabsf(restitutionVel) >= CAR_RESTITUTION_VEL_THRESH
        ? BALL_WORLD_RESTITUTION * -restitutionVel
        : 0.f;
    bounce = fmaxf(bounce, 0.f);

    const float posError = fmaxf(contact.depth, 0.f) * CAR_CONTACT_ERP / PHYS_DT;
    const float posImpulse = posError * row.jacInv;
    const float velImpulse = (bounce - relVel) * row.jacInv;

    if (!splitCorrection)
    {
        row.rhs = velImpulse;
    }
    else if (-contact.depth > CAR_SPLIT_PENETRATION_THRESH)
    {
        row.rhs = posImpulse + velImpulse;
    }
    else
    {
        row.rhs = velImpulse;
        row.rhsPen = posImpulse;
    }

    return row;
}

CARL_D CARL_FI BallArenaSolverRow makeBallArenaFrictionRow(
    const BallArenaSolverBody& body,
    const BallArenaContact& contact,
    const Vec3& relPos,
    float ballInvInertia = BALL_INV_INERTIA)
{
    const Vec3 pointVel = body.vel + body.ang.cross(relPos);
    const float normalVel = contact.normal.dot(pointVel);
    Vec3 tangent = pointVel - contact.normal * normalVel;
    const float tangentLenSq = tangent.lenSq();

    tangent = tangentLenSq > 1e-8f
        ? tangent * rsqrtf(tangentLenSq)
        : fallbackTangent(contact.normal);

    BallArenaSolverRow row = makeBallArenaAxisRow(tangent, relPos, ballInvInertia);
    const float tangentVel = ballArenaRowVelocity(row, body.vel, body.ang);
    row.rhs = -tangentVel * row.jacInv;
    row.upper = 0.f;

    return row;
}

CARL_D CARL_FI void applyBallArenaImpulse(
    BallArenaSolverBody& body,
    const BallArenaSolverRow& row,
    float impulse,
    bool split,
    float ballInvInertia = BALL_INV_INERTIA)
{
    Vec3& linear = split ? body.pushVel : body.deltaVel;
    Vec3& angular = split ? body.pushAng : body.deltaAng;

    linear = linear + row.axis * (BALL_INV_MASS * impulse);
    angular = angular + row.relCross * (ballInvInertia * impulse);
}

CARL_D CARL_FI void resolveBallArenaSplit(
    BallArenaSolverBody& body,
    BallArenaSolverRow& row,
    float ballInvInertia = BALL_INV_INERTIA)
{
    if (row.rhsPen == 0.f) return;

    const float relVel = ballArenaRowVelocity(row, body.pushVel, body.pushAng);

    const float impulse = solveLowerImpulse(
        row.rhsPen, 0.f,
        row.jacInv, relVel,
        row.lower,
        row.appliedPush);

    applyBallArenaImpulse(body, row, impulse, true, ballInvInertia);
}

CARL_D CARL_FI void resolveBallArenaNormal(
    BallArenaSolverBody& body,
    BallArenaSolverRow& row,
    float ballInvInertia = BALL_INV_INERTIA)
{
    const float relVel = ballArenaRowVelocity(row, body.deltaVel, body.deltaAng);
    const float impulse = solveLowerImpulse(
        row.rhs, 0.f, row.jacInv, 
        relVel, row.lower, row.applied);

    applyBallArenaImpulse(body, row, impulse, false, ballInvInertia);
}

CARL_D CARL_FI void resolveBallArenaFriction(
    BallArenaSolverBody& body,
    BallArenaSolverRow& row,
    float maxImpulse,
    float ballInvInertia = BALL_INV_INERTIA)
{
    const float relVel = ballArenaRowVelocity(
        row, body.deltaVel, body.deltaAng);
    const float impulse = solveImpulse(
        row.rhs, 0.f,
        row.jacInv, relVel,
        -maxImpulse,
        maxImpulse,
        row.applied);

    applyBallArenaImpulse(body, row, impulse, false, ballInvInertia);
}

CARL_D CARL_FI void clampBallArenaVelocity(BallArenaSolverBody& body)
{
    const float speedSq = body.vel.lenSq();
    if (speedSq > BALL_MAX_SPEED * BALL_MAX_SPEED)
    {
        body.vel = body.vel * (BALL_MAX_SPEED * rsqrtf(speedSq));
    }

    const float angSpeedSq = body.ang.lenSq();
    if (angSpeedSq > BALL_MAX_ANG_SPEED * BALL_MAX_ANG_SPEED)
    {
        body.ang = body.ang * (BALL_MAX_ANG_SPEED * rsqrtf(angSpeedSq));
    }
}

CARL_D CARL_FI void solveBallArenaContactsWithScratch(
    BallArenaSolverBody& body,
    const BallArenaContact* contacts,
    int count,
    bool ballWasHit,
    BallArenaSolverRow* splitRows,
    float ballInvInertia = BALL_INV_INERTIA)
{
    if (count == 0) return;

    if (count == 1)
    {
        const Vec3 relPos = contacts[0].relPos;
        const bool splitCorrection = !ballWasHit || contacts[0].normal.z < 0.999f;
        if (splitCorrection)
        {
            auto splitRow = makeBallArenaNormalRow(body, contacts[0], relPos, true, ballInvInertia);
            resolveBallArenaSplit(body, splitRow, ballInvInertia);
        }
        auto normalRow = makeBallArenaNormalRow(body, contacts[0], relPos, false, ballInvInertia);
        auto frictionRow = makeBallArenaFrictionRow(body, contacts[0], relPos, ballInvInertia);
        resolveBallArenaNormal(body, normalRow, ballInvInertia);
        const float maxImpulse = BALL_WORLD_FRICTION * normalRow.applied;
        if (maxImpulse > 0.f)
        {
            resolveBallArenaFriction(body, frictionRow, maxImpulse, ballInvInertia);
        }
        body.vel = body.vel + body.deltaVel;
        body.ang = body.ang + body.deltaAng;
        clampBallArenaVelocity(body);
        return;
    }

    Vec3 totalNormal = Vec3::zero();
    float totalRadius = 0.f;

    // Omit split correction for an isolated floor contact immediately after a hit.
    const bool splitCorrection = !ballWasHit
        || count != 1
        || contacts[0].normal.z < 0.999f;

    for (int i = 0; i < count; i++)
    {
        const Vec3 relPos = contacts[i].relPos;

        splitRows[i] = makeBallArenaNormalRow(body, contacts[i], relPos, splitCorrection, ballInvInertia);
        totalNormal = totalNormal + contacts[i].normal;
        totalRadius += sqrtf(relPos.lenSq());
    }
    
    // Use one averaged contact for normal and friction impulses
    BallArenaContact average{};
    average.normal = totalNormal * (1.f / count);
    average.relPos = average.normal * (-totalRadius / count);
    average.depth = -totalRadius / count;

    auto normalRow = makeBallArenaNormalRow(body, average, average.relPos, false, ballInvInertia);
    auto frictionRow = makeBallArenaFrictionRow(body, average, average.relPos, ballInvInertia);

    // Resolve penetration separately for each contact
    for (int iter = 0; iter < CAR_SOLVER_ITERS; iter++)
    {
        for (int i = 0; i < count; i++)
        {
            resolveBallArenaSplit(body, splitRows[i], ballInvInertia);
        }
    }

    for (int iter = 0; iter < CAR_SOLVER_ITERS; iter++)
    {
        resolveBallArenaNormal(body, normalRow, ballInvInertia);
        const float maxImpulse = BALL_WORLD_FRICTION * normalRow.applied;

        if (maxImpulse > 0.f)
        {
            resolveBallArenaFriction(body, frictionRow, maxImpulse, ballInvInertia);
        }
    }

    body.vel = body.vel + body.deltaVel;
    body.ang = body.ang + body.deltaAng;

    clampBallArenaVelocity(body);
}

template <int MaxContacts = MAX_BALL_ARENA_CONTACTS>
CARL_D CARL_FI void solveBallArenaContacts(
    BallArenaSolverBody& body,
    const BallArenaContact* contacts,
    int count,
    bool ballWasHit,
    float ballInvInertia = BALL_INV_INERTIA)
{
    if (count == 0) return;

    if (count == 1)
    {
        solveBallArenaContactsWithScratch(body, contacts, count, ballWasHit, nullptr, ballInvInertia);
        return;
    }

    BallArenaSolverRow splitRows[MaxContacts];
    solveBallArenaContactsWithScratch(body, contacts, count, ballWasHit, splitRows, ballInvInertia);
}
