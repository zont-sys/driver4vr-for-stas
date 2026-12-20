#ifndef HUMANOIDDETECTOR_H
#define HUMANOIDDETECTOR_H

#include "Humanoid.h"
#include "KinectFrames.h"

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

class HumanoidDetector {
public:
    struct Point3 {
        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
    };

    struct HeadBox {
        bool found = false;
        float widthM = 0.0f;
        float worldX = 0.0f;
        float worldZ = 0.0f;
        int minX = 0;
        int minY = 0;
        int maxX = 0;
        int maxY = 0;
    };

    struct TrackedPerson {
        int id = -1;
        int minX = 0;
        int minY = 0;
        int maxX = 0;
        int maxY = 0;

        float centerX = 0.0f;
        float centerY = 0.0f;
        float depthMm = 0.0f;

        float bottomAboveGroundMm = 0.0f;
        float centerAboveGroundMm = 0.0f;
        float topAboveGroundMm = 0.0f;
        bool groundValid = false;

        HeadBox head;

        int framesSinceSeen = 0;
        bool justFound = false;
        bool suspectedFurniture = false;
    };

    struct Candidate {
        int minX = 0;
        int minY = 0;
        int maxX = 0;
        int maxY = 0;

        float centerX = 0.0f;
        float centerY = 0.0f;
        float depthMm = 0.0f;

        float worldXmm = 0.0f;
        float worldYmm = 0.0f;
        float worldZmm = 0.0f;

        float bottomAboveGroundMm = 0.0f;
        float centerAboveGroundMm = 0.0f;
        float topAboveGroundMm = 0.0f;
        bool groundValid = false;

        int framesSeen = 1;
        int framesMissed = 0;
    };

    enum class RejectReason {
        TooSmall,
        TooNarrow,
        TooWide,
        TooTall,
        TooDeep,
        TooSparse,
        TooCloseToEdge,
        PoorBodyShape,
        TooFarFromFloor,
        TooFarAway,
        Opening
    };

    struct RejectedBlob {
        RejectReason reason = RejectReason::TooSmall;
        int minX = 0;
        int minY = 0;
        int maxX = 0;
        int maxY = 0;
    };

    struct DebugEvent {
        bool found = false;
        int id = -1;
        std::string reason;
    };

    struct ColorEvidence {
        bool available = false;
        bool reliable = false;
        float skinInHead = 0.0f;
        float skinInBody = 0.0f;
        float contrast = 0.0f;
        float brightness = 0.0f;
        bool supportsHuman = false;
    };

    enum class BodyPart : uint8_t {
        None = 0,
        Head,
        Torso,
        UpperArmL, LowerArmL,
        UpperArmR, LowerArmR,
        UpperLegL, LowerLegL,
        UpperLegR, LowerLegR,
        Count
    };

    static const char* BodyPartName(BodyPart part);

    struct BodyPartInfo {
        bool valid = false;
        int pointCount = 0;
        Point3 centroid;
        float pixelX = 0.0f;
        float pixelY = 0.0f;

        Point3 axis;
        Point3 endA;
        Point3 endB;
        float length = 0.0f;
        float radiusMm = 0.0f;
    };

    struct SegmentedPerson {
        int id = -1;
        float heightMm = 0.0f;
        bool headUsed = false;
        float nearMm = 0.0f;
        float farMm = 0.0f;

        Point3 right;
        Point3 forward;
        Point3 up;
        float heightOffset = 0.0f;
        bool floorUsed = false;

        float airborneMm = 0.0f;

        float shoulderLineDegrees = 0.0f;
        float shoulderLineConfidence = 0.0f;
        std::array<BodyPartInfo, static_cast<size_t>(BodyPart::Count)> parts;

        const BodyPartInfo& Get(BodyPart part) const { return parts[static_cast<size_t>(part)]; }
    };

    struct BodySegmentation {
        int width = 0;
        int height = 0;
        std::vector<uint8_t> part;
        std::vector<uint8_t> owner;
        std::vector<uint8_t> shade;
        std::vector<SegmentedPerson> people;
    };

    struct SegmentationSettings {
        float shoulderHeight = 0.818f;
        float hipHeight = 0.530f;
        float crotchHeight = 0.500f;
        float lowestArmHeight = 0.360f;
        float headLength = 0.130f;
        float headHalfWidth = 0.085f;
        float headHalfDepthMm = 170.0f;
        float torsoHalfWidthHips = 0.095f;
        float torsoHalfWidthShoulders = 0.115f;
        float torsoMargin = 0.010f;
        float shoulderHalfSpan = 0.120f;
        float hipHalfSpan = 0.060f;
        float upperArmLength = 0.186f;
        float lowerArmLength = 0.254f;
        float upperLegLength = 0.245f;

        float armAdoptReachScale = 1.10f;
        float armAdoptMinimumInside = 0.85f;

        float armRootRadius = 0.20f;
        float armLinkDepthMm = 150.0f;
        float armInFrontMm = 65.0f;
        float minimumHeightMm = 900.0f;
        float maximumHeightMm = 2300.0f;
        float edgeToleranceScale = 1.2f;
        float chestDepthTrimMm = 220.0f;
        bool compensateChestPitch = true;

        float maximumFloorSidewaysTilt = 0.30f;
        bool detectSitting = true;

        float maximumBodyWidth = 0.55f;
        float implausibleHeightBelowMm = 700.0f;
        float implausibleHeightAboveMm = 2250.0f;
    };

    HumanoidDetector();

    float minDistanceMm = 500.0f;
    float maxDistanceMm = 6000.0f;

    struct SensorSettings {
        int pointStep;

        float joinBaseMm;
        float joinGrowthMm;

        float floorBaseMm;
        float floorGrowthMm;

        float wallBaseMm;
        float wallGrowthMm;

        float nearLimitMm;

        float maxNewPersonDistanceMm;
    };

    SensorSettings v1 = { 4, 70.0f, 6.0f, 45.0f, 8.0f, 45.0f, 5.0f, 700.0f, 4300.0f };
    SensorSettings v2 = { 2, 55.0f, 3.0f, 35.0f, 3.0f, 35.0f, 2.5f, 500.0f, 5000.0f };

    int minimumPointCount = 40;

    int minimumFragmentPoints = 10;

    bool useCuda = true;

    bool segmentBodies = true;
    int maxSegmentedBodies = 0;
    SegmentationSettings segmentation;

    bool useColorEvidence = true;
    float darkBrightness = 40.0f;
    float brightBrightness = 235.0f;
    float skinInHeadToSupport = 0.20f;
    float skinInBodyToSupport = 0.05f;
    float contrastToSupport = 0.15f;
    int framesWithColorToConfirm = 4;

    bool enableFloorRemoval = true;

    int floorUpdateIntervalFrames = 10;
    int floorMinimumSamples = 60;
    int floorRansacAttempts = 300;
    float floorLowCoverage = 0.05f;
    float floorLowestShare = 0.12f;
    float floorMinimumNormalY = 0.80f;
    int floorHoldAfterTiltFrames = 20;
    int floorLossAttempts = 40;
    float floorMinimumCoverage = 0.12f;

    bool enableWallRemoval = true;
    int wallUpdateIntervalFrames = 6;
    int wallUpdatesToConfirm = 3;
    float wallMinimumWidthM = 1.5f;

    float wallMaximumDistanceMm = 4200.0f;
    float wallMinimumHeightM = 0.8f;
    float wallMinimumShare = 0.10f;
    float wallMinimumCoverage = 0.45f;

    float minimumPersonHeightM;
    float maximumPersonHeightM;
    float minimumPersonWidthM;
    float maximumPersonWidthM;
    float maximumPersonDepthM;

    float minimumHeightToWidth = 1.2f;

    float maximumNewPersonHeightM = 2.2f;

    float minimumBodyToHeadRatio = 1.1f;

    float minimumFillRatio = 0.25f;

    float minimumCoreFillRatio = 0.50f;

    float flatSheetWidthM = 0.90f;
    float flatSheetDepthM = 0.30f;

    float minimumTopAboveFloorMm = 1000.0f;
    float maximumTopAboveFloorMm = 2500.0f;
    float maximumBottomAboveFloorMm = 1000.0f;

    bool allowNewPersonAtImageEdge = false;

    int maxPeople = 6;
    int framesToConfirmPerson = 5;
    int candidateMaxMissedFrames = 3;

    int framesWithHeadToConfirm = 3;

    int roomLearningFrames = 90;
    float movementToConfirmMm = 400.0f;
    bool requireMovementToConfirm = false;
    float farNeedsMovementMm = 3200.0f;

    int framesToLosePerson = 45;
    int framesToLosePersonAtEdge = 30;

    int framesInOpeningToDrop = 15;

    float openingMaximumRoughnessMm = 14.0f;
    float openingMinimumFillRatio = 0.78f;

    float minimumPlaneRoughnessMm = 14.0f;

    int framesToProveProvisional = 150;

    int framesStillWithoutHeadToDrop = 150;
    float stillnessToleranceMm = 150.0f;

    bool dropFurnitureLikePeople = true;
    float everFaceSkin = 0.25f;
    int faceMemoryFrames = 240;
    float identityGuardSkin = 0.18f;
    float backgroundForegroundMax = 0.20f;
    int framesBackgroundToDrop = 150;
    float noFaceSkinStrong = 0.05f;
    int noFaceLocalisedFramesStrong = 120;
    float noFaceSkinWeak = 0.12f;
    int framesLocalisedWhenFaceElsewhere = 45;
    float localisedBaseMm = 250.0f;
    float localisedGrowthMm = 60.0f;
    int framesStillNoFaceToDrop = 240;
    int framesColourReliableToDrop = 90;

    int framesStillNoColourToDrop = 450;
    float faceSkinInHead = 0.70f;
    float furnitureSpotRadiusMm = 650.0f;
    int furnitureSpotFrames = 9000;
    int framesToPredict = 3;

    float trackDistanceMm = 700.0f;
    float trackDistanceGrowthMm = 40.0f;

    float positionSmoothing = 0.60f;
    float boxSmoothing = 0.70f;
    float velocitySmoothing = 0.25f;
    float velocityDamping = 0.60f;

    const std::vector<TrackedPerson>& Update(const DepthFrame& frame);

    void ResetTracking();
    void OnCameraMoved();
    void OnCameraTilted(float pitchDeltaDegrees);
    unsigned long long CameraMovedCount() const { return cameraMovedCount; }
    void SetTrace(bool enabled) { traceEnabled = enabled; }
    std::string TakeTrace() { std::string text; text.swap(traceText); return text; }
    unsigned long long CameraUnknownMoveCount() const { return cameraUnknownMoveCount; }
    long long CameraTiltTotalCentidegrees() const { return cameraTiltTotalCentidegrees; }

    std::vector<DebugEvent> TakeDebugEvents();

    unsigned long long cameraMovedCount = 0;
    bool traceEnabled = false;
    std::string traceText;
    unsigned long long cameraUnknownMoveCount = 0;
    long long cameraTiltTotalCentidegrees = 0;
    void ForgetRoomAfterCameraMove();
    bool HasFloor() const { return floor.valid; }
    bool GetFloorPlane(float& nx, float& ny, float& nz, float& distanceMm) const {
        nx = floor.normal.x; ny = floor.normal.y; nz = floor.normal.z; distanceMm = floor.distance;
        return floor.valid;
    }

    const std::vector<Point3>& GetPointCloud() const;
    const std::vector<TrackedPerson>& GetTrackedPeople() const;
    const std::vector<Candidate>& GetSearchers() const;
    const std::vector<RejectedBlob>& GetRejectedBlobs() const;

    std::shared_ptr<const BodySegmentation> GetBodySegmentation() const;

private:
    struct CameraModel {
        float fx = 1.0f;
        float fy = 1.0f;
        float cx = 0.0f;
        float cy = 0.0f;
    };

    struct Point {
        int x = 0;
        int y = 0;
        Point3 position;
        float height = 0.0f;
        bool isBackdrop = false;
    };

    struct Plane {
        bool valid = false;
        Point3 normal;
        float distance = 0.0f;
    };

    struct WallTrial {
        Plane plane;
        int agreed = 1;
        int missed = 0;
    };

    struct Cluster {
        std::vector<int> pointIndices;
        int minX = 0;
        int minY = 0;
        int maxX = 0;
        int maxY = 0;
        bool touchesLeft = false;
        bool touchesRight = false;
        bool carved = false;

        void Add(int pointIndex, const Point& point);
    };

    struct Blob {
        Cluster cluster;

        int minX = 0;
        int minY = 0;
        int maxX = 0;
        int maxY = 0;

        Point3 center;
        float widthM = 0.0f;
        float heightM = 0.0f;
        float depthM = 0.0f;
        float fillRatio = 0.0f;
        float coreFillRatio = 0.0f;
        float planeRoughnessMm = 0.0f;
        float foregroundRatio = 0.0f;
        ColorEvidence color;
        bool inOpening = false;

        bool groundValid = false;
        float bottomAboveGroundMm = 0.0f;
        float centerAboveGroundMm = 0.0f;
        float topAboveGroundMm = 0.0f;

        HeadBox head;

        bool looksHuman = false;
        RejectReason reason = RejectReason::PoorBodyShape;
        bool used = false;
    };

    struct Track {
        int id = -1;

        float x = 0.0f;
        float y = 0.0f;
        float z = 0.0f;
        float velocityX = 0.0f;
        float velocityY = 0.0f;
        float velocityZ = 0.0f;

        float heightM = 0.0f;
        float widthM = 0.0f;

        float bottomAboveGroundMm = 0.0f;
        float centerAboveGroundMm = 0.0f;
        float topAboveGroundMm = 0.0f;
        bool groundValid = false;

        int minX = 0;
        int minY = 0;
        int maxX = 0;
        int maxY = 0;

        HeadBox head;
        int framesSinceHead = 0;

        bool hasShownHead = false;
        int framesStill = 0;
        Point3 stillAnchor;

        int framesSinceSeen = 0;
        int framesAlive = 0;
        int colorFrames = 0;

        bool provisional = false;
        Point3 startPosition;
        float movedMm = 0.0f;
        int framesProvisional = 0;

        float maxForeground = 0.0f;
        int colourReliableFrames = 0;
        float skinHeadAverage = 0.0f;
        int framesSinceFace = 100000;
        float skinLong = -1.0f;
        Point3 wanderAnchor;
        float wanderDev = 0.0f;
        int localisedFrames = 0;

        float bodyHeightMm = 0.0f;
        int bodyHeightDisagree = 0;
        Point3 lastHeadPos = { 0, 0, 0 };
        bool lastHeadValid = false;
        int lastHeadCount = 0;
        int framesSinceHeadPos = 1000;
        float groundBottomMm = 0.0f;
        float sitShiftMm = 0.0f;
        int sitMissed = 0;
        float groundHeadMm = 0.0f;

        int framesInOpening = 0;
        int matchedBlob = -1;
        float planeRoughnessMm = 0.0f;
        float fillRatio = 0.0f;
        bool remove = false;
        std::string removeReason;
    };

    struct CandidateInfo {
        Candidate publicData;
        Point3 firstPosition;
        float heightM = 0.0f;
        float widthM = 0.0f;
        HeadBox head;
        float foregroundRatio = 0.0f;
        int headFrames = 0;
        int colorFrames = 0;
        ColorEvidence lastColor;
        float movedMm = 0.0f;
    };

    std::vector<Track> tracks;
    std::vector<CandidateInfo> candidates;
    std::vector<Candidate> publicCandidates;
    std::vector<TrackedPerson> publishedPeople;
    std::vector<Point3> lastPointCloud;
    std::vector<RejectedBlob> rejectedBlobs;
    std::vector<DebugEvent> debugEvents;
    std::shared_ptr<const BodySegmentation> latestSegmentation;

    struct FurnitureSpot {
        Point3 position;
        int framesLeft = 0;
    };
    std::vector<FurnitureSpot> furnitureSpots;

    Plane floor;
    std::vector<WallTrial> wallTrials;
    std::vector<Plane> walls;
    int framesSinceWallUpdate = 0;
    int framesSinceStart = 0;
    int framesSinceFloorUpdate = 0;
    int floorDisagreeCount = 0;
    bool floorNeedsFreshStart = true;
    int floorHoldFrames = 0;
    int ignoreMotionFrames = 0;

    std::vector<float> backgroundDepth;
    int backgroundGridWidth = 0;
    float backgroundFadeRate = 0.002f;
    std::mt19937 random;

    bool personIdInUse[64] = {};

    CameraModel GetCameraModel(const DepthFrame& frame) const;
    std::vector<Point> BuildPointCloud(const DepthFrame& frame, const CameraModel& camera,
                                       const SensorSettings& sensor) const;
    void UpdateFloor(const std::vector<Point>& points, const DepthFrame& frame,
                     const SensorSettings& sensor);
    void RefinePlane(Plane& plane, const std::vector<Point3>& samples,
                     float baseMm, float growthMm) const;
    void ApplyFloor(std::vector<Point>& points, const SensorSettings& sensor) const;
    void UpdateWalls(const std::vector<Point>& points, const DepthFrame& frame,
                     const SensorSettings& sensor);
    void ApplyWalls(std::vector<Point>& points, const SensorSettings& sensor) const;
    const Track* FindTrackedPersonAt(int pixelX, int pixelY) const;
    bool IsInsideTrackedPerson(int pixelX, int pixelY) const;
    bool ClustersOnGpu(const std::vector<Point>& points, const DepthFrame& frame, int step, int gridWidth, int gridHeight, const std::vector<int>& cell,
                       const SensorSettings& sensor, float joinScale, std::vector<Cluster>& result) const;
    std::vector<Cluster> FindClusters(const std::vector<Point>& points, const DepthFrame& frame,
                                      const SensorSettings& sensor,
                                      const std::vector<int>* onlyThesePoints = nullptr,
                                      float joinScale = 1.0f) const;
    std::vector<Cluster> SeparateOversized(std::vector<Cluster> clusters,
                                           const std::vector<Point>& points, const DepthFrame& frame,
                                           const SensorSettings& sensor) const;
    std::vector<Cluster> AttachHeads(std::vector<Cluster> clusters,
                                     const std::vector<Point>& points) const;
    std::vector<Cluster> SplitWideClusters(const std::vector<Cluster>& clusters,
                                           const std::vector<Point>& points) const;
    std::vector<Blob> MeasureBlobs(const std::vector<Cluster>& clusters,
                                   const std::vector<Point>& points,
                                   const DepthFrame& frame, const SensorSettings& sensor) const;
    void UpdateBackground(const std::vector<Point>& points, const DepthFrame& frame,
                          const SensorSettings& sensor);
    void MatchTracks(std::vector<Blob>& blobs, const DepthFrame& frame);
    void UpdateCandidates(std::vector<Blob>& blobs);
    void SegmentBodies(const std::vector<Point>& points, const std::vector<Blob>& blobs,
                       const DepthFrame& frame, const SensorSettings& sensor,
                       BodySegmentation& result);
    void PublishTracks();

    ColorEvidence MeasureColor(const Blob& blob, const std::vector<Point>& points,
                               const DepthFrame& frame, float blobDepthMm) const;
    HeadBox DetectHead(const Cluster& cluster, const std::vector<Point>& points,
                       float topHeightMm) const;
    void ClassifyBlob(Blob& blob, const SensorSettings& sensor) const;
    bool IsLooseMatch(const Blob& blob, const Track& track) const;
    bool OverlapsKnownPerson(const Blob& blob) const;
    float TrackDistanceLimit(const Track& track) const;

    int ClaimPersonId();
    void FreePersonId(int id);
    void RebuildPublicCandidates();

    static float Distance(const Point3& a, const Point3& b);
};

#endif