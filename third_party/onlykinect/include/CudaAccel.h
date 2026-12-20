#ifndef ONLYKINECT_CUDAACCEL_H
#define ONLYKINECT_CUDAACCEL_H

#if defined(ONLYKINECT_CUDA) || defined(ONLYKINECT_METAL)
namespace OnlyKinectCuda {
    bool Available();
    const char* DeviceName();

    bool ConnectedComponents(int gridWidth, int gridHeight, const int* cellPoint, const float* x, const float* y, const float* z,
                             float joinBaseMm, float joinGrowthMm, float joinScale, int reach, int* rootOut);
}
#else
namespace OnlyKinectCuda {
    inline bool Available() { return false; }
    inline const char* DeviceName() { return ""; }
    inline bool ConnectedComponents(int, int, const int*, const float*, const float*, const float*, float, float, float, int, int*) { return false; }
}
#endif

#endif
