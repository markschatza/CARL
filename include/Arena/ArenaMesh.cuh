#pragma once

#include "../AABB.cuh"
#include "TriMesh.cuh"
#include "BroadPhaseGrid.cuh"

#include "../Cuda/Math.cuh"
#include "../Cuda/Common.cuh"
#include "../Cuda/DeviceArray.cuh"

struct ArenaMesh
{
    GameMode gameMode = GAME_MODE_SOCCAR;
    int nTris;
    int nVerts;
    int nCells;

    Vec3 arenaMin;
    Vec3 gridDims;
    Vec3 cellSize;
    int gridWidth;
    int gridCross;

    Vec3 ballGridDims;
    Vec3 ballCellSize;
    int ballGridWidth;
    int ballGridCross;

    int numAnalyticPlanes = 4;
    Vec3 planeNormals[6];
    float planeOffsets[6];
    float ballRadius = BALL_COLLISION_RADIUS;
    float ballArenaContactBreak = BALL_ARENA_CONTACT_BREAK_SOCCAR;

    DeviceArray<Vec3> verts;
    DeviceArray<Vec3> norms;
    DeviceArray<Int3> tris;

    DeviceArray<Vec3> aabbMin;
    DeviceArray<Vec3> aabbMax;
    DeviceArray<Int3> cellLow;
    DeviceArray<Vec3> triAngs;

    DeviceArray<Vec3> nativeEdgeAngles;
    DeviceArray<int>  nativeEdgeFlags;
    DeviceArray<int>  nativeMesh;
    DeviceArray<int>  nativeOrder;
    DeviceArray<Vec3> nativeV0;
    DeviceArray<Vec3> nativeV1;
    DeviceArray<Vec3> nativeV2;
    bool hasNativeMetadata = false;

    DeviceArray<int> carTriIdx;
    DeviceArray<int> ballTriIdx;
    DeviceArray<int> carPrefix;
    DeviceArray<int> ballPrefix;

    explicit ArenaMesh(GameMode mode = GAME_MODE_SOCCAR);

    CARL_D CARL_FI int numTrisInCell(int c) const
    {
        return carPrefix[c + 1] - carPrefix[c];
    }

    CARL_D CARL_FI AABB getTriAABB(int tri) const
    {
        return {
            Vec3::ldg(aabbMin[tri]),
            Vec3::ldg(aabbMax[tri])
        };
    }

    CARL_HD CARL_FI Int3 aabbToCell3D(const Vec3& p) const
    {
        return ((p - arenaMin) / cellSize)
            .max(0.f)
            .min(gridDims - 1.f)
            .toInt3();
    }

    CARL_HD CARL_FI int cell3DToFlatIdx(const Int3& c) const
    {
        return c.x + c.y * gridWidth + c.z * gridCross;
    }

    CARL_HD CARL_FI Int3 aabbToBallCell3D(const Vec3& p) const
    {
        return ((p - arenaMin) / ballCellSize)
            .max(0.f)
            .min(ballGridDims - 1.f)
            .toInt3();
    }

    CARL_HD CARL_FI int ballCell3DToFlatIdx(const Int3& c) const
    {
        return c.x + c.y * ballGridWidth + c.z * ballGridCross;
    }

    CARL_D CARL_FI Tri ldg(int tri) const
    {
        const Int3 idx = tris[tri];
        return {
            Vec3::ldg(verts[idx.x]),
            Vec3::ldg(verts[idx.y]),
            Vec3::ldg(verts[idx.z])
        };
    }
};
