#pragma once

#include "State/GameState.cuh"
#include "RLConstants.cuh"
#include "State/Events.cuh"

CARL_HD CARL_FI int checkHoopsGoalScorer(const Vec3& ballPos)
{
    if (ballPos.z >= HOOPS_GOAL_SCORE_THRESHOLD_Z) return 0;

    const float dy = fabsf(ballPos.y) * HOOPS_GOAL_SCORE_Y_SCALE - HOOPS_GOAL_SCORE_CENTER_Y;
    const float distSq = ballPos.x * ballPos.x + dy * dy;
    if (distSq >= HOOPS_GOAL_SCORE_RADIUS * HOOPS_GOAL_SCORE_RADIUS) return 0;

    return ballPos.y > 0.f ? 1 : -1;
}

CARL_D CARL_FI void detectGoal(
    GameState* __restrict__ state,
    int simIdx,
    const Vec3& ballPos,
    EventBuffer events = {})
{
    GoalState& goal = state->goals[simIdx];

    int scorer = 0;
    if (state->isHoops())
    {
        scorer = checkHoopsGoalScorer(ballPos);
    }
    else
    {
        const float threshold = SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y + BALL_RADIUS;
        scorer = ballPos.y >  threshold ?  1
               : ballPos.y < -threshold ? -1 : 0;
    }

    if (!scorer || goal.lastScorer != 0) return;

    if (events.enabled())
    {
        events.ball(simIdx, EVENT_GOAL);
        events.goalSide[simIdx] = scorer;
        events.ballSurfaces[simIdx] = -1;
    }
    
    if (scorer > 0)
    {
        goal.blueScore++;
    }
    else
    {
        goal.orangeScore++;
    }

    goal.lastScorer = scorer;
    goal.tick = state->laneTick(simIdx);
}
