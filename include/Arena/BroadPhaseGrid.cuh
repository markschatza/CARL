#pragma once

#include <vector>
#include <utility>
#include <algorithm>

#include "../Cuda/Math.cuh"
#include "../Cuda/Common.cuh"
#include "../RLConstants.cuh"

CARL_CONSTEXPR Vec3 GRID_DIMS = { 48.f, 48.f, 10.f };
CARL_CONSTEXPR Vec3 CELL_SIZE = (ARENA_MAX - ARENA_MIN) / GRID_DIMS;

CARL_CONSTEXPR Vec3 HOOPS_GRID_DIMS = { 34.f, 40.f, 10.f };
CARL_CONSTEXPR Vec3 HOOPS_CELL_SIZE = (HOOPS_ARENA_MAX - HOOPS_ARENA_MIN) / HOOPS_GRID_DIMS;

CARL_CONSTEXPR Vec3 HOOPS_BALL_GRID_DIMS = { 120.f, 148.f, 36.f };
CARL_CONSTEXPR Vec3 HOOPS_BALL_CELL_SIZE = (HOOPS_ARENA_MAX - HOOPS_ARENA_MIN) / HOOPS_BALL_GRID_DIMS;

CARL_HD CARL_FI Int3 aabbToCell3D(
    const Vec3& p,
    const Vec3& arenaMin,
    const Vec3& gridDims,
    const Vec3& cellSize)
{
    return ((p - arenaMin) / cellSize)
        .max(0.f)
        .min(gridDims - 1.f)
        .toInt3();
}

CARL_HD CARL_FI Int3 aabbToCell3D(const Vec3& p)
{
    return aabbToCell3D(p, ARENA_MIN, GRID_DIMS, CELL_SIZE);
}

CARL_HD CARL_FI int cell3DToFlatIdx(const Int3& c, int width, int cross)
{
    return c.x + c.y * width + c.z * cross;
}

CARL_HD CARL_FI int cell3DToFlatIdx(const Int3& c)
{
    constexpr int WIDTH = (int)GRID_DIMS.x;
    constexpr int CROSS = WIDTH * (int)GRID_DIMS.y;

    return cell3DToFlatIdx(c, WIDTH, CROSS);
}

inline std::vector<Int3> triCellLows(
    const std::vector<Vec3>& aabbMin,
    const Vec3& arenaMin = ARENA_MIN,
    const Vec3& gridDims = GRID_DIMS,
    const Vec3& cellSize = CELL_SIZE)
{
    std::vector<Int3> lows;
    lows.reserve(aabbMin.size());

    for (const Vec3& lo : aabbMin)
    {
        lows.push_back(aabbToCell3D(lo, arenaMin, gridDims, cellSize).sub(1).max(0));
    }

    return lows;
}

inline std::pair<std::vector<int>, std::vector<int>> buildBallGrid(
    const std::vector<Vec3>& aabbMin,
    const std::vector<Vec3>& aabbMax,
    float margin)
{
    const int nTris = (int)aabbMin.size();
    const int nCells = (int)GRID_DIMS.prod();
    const Vec3 pad = Vec3::fill(margin);

    std::vector<std::vector<int>> cells(nCells);

    for (int i = 0; i < nTris; i++)
    {
        const Int3 lo = aabbToCell3D(aabbMin[i] - pad);
        const Int3 hi = aabbToCell3D(aabbMax[i] + pad);

        for (int x = lo.x; x <= hi.x; x++)
        for (int y = lo.y; y <= hi.y; y++)
        for (int z = lo.z; z <= hi.z; z++)
        {
            cells[cell3DToFlatIdx({ x, y, z })].push_back(i);
        }
    }

    std::vector<int> prefix(nCells + 1, 0);
    for (int c = 0; c < nCells; c++)
    {
        prefix[c + 1] = prefix[c] + (int)cells[c].size();
    }

    std::vector<int> triIdx(prefix.back());
    for (int c = 0; c < nCells; c++)
    {
        std::copy(cells[c].begin(), cells[c].end(), triIdx.begin() + prefix[c]);
    }

    return { std::move(triIdx), std::move(prefix) };
}

inline std::pair<std::vector<int>, std::vector<int>> buildGrid(
    const std::vector<Int3>& cellLow,
    const std::vector<Vec3>& aabbMax,
    const Vec3& arenaMin = ARENA_MIN,
    const Vec3& gridDims = GRID_DIMS,
    const Vec3& cellSize = CELL_SIZE)
{
    const int nTris  = (int)cellLow.size();
    const int width  = (int)gridDims.x;
    const int cross  = width * (int)gridDims.y;
    const int nCells = cross * (int)gridDims.z;

    std::vector<std::vector<int>> cells(nCells);

    for (int i = 0; i < nTris; i++)
    {
        const Int3 lo = cellLow[i];
        const Int3 hi = aabbToCell3D(aabbMax[i], arenaMin, gridDims, cellSize);

        for (int x = lo.x; x <= hi.x; x++)
        for (int y = lo.y; y <= hi.y; y++)
        for (int z = lo.z; z <= hi.z; z++)
        {
            cells[cell3DToFlatIdx({ x, y, z }, width, cross)].push_back(i);
        }
    }

    std::vector<int> prefix(nCells + 1, 0);
    for (int c = 0; c < nCells; c++)
    {
        prefix[c + 1] = prefix[c] + (int)cells[c].size();
    }

    std::vector<int> triIdx(prefix.back());
    for (int c = 0; c < nCells; c++)
    {
        std::copy(cells[c].begin(), cells[c].end(), triIdx.begin() + prefix[c]);
    }

    return { std::move(triIdx), std::move(prefix) };
}
