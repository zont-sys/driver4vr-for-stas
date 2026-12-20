#ifndef HUMANOID_H
#define HUMANOID_H

#include <array>
#include <cstddef>

struct Vector3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

struct Quaternion {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
};

class Humanoid {
public:
    enum class JointType {
        SpineBase,
        SpineMid,
        Neck,
        Head,

        ShoulderLeft,
        ElbowLeft,
        WristLeft,
        HandLeft,

        ShoulderRight,
        ElbowRight,
        WristRight,
        HandRight,

        HipLeft,
        KneeLeft,
        AnkleLeft,
        FootLeft,

        HipRight,
        KneeRight,
        AnkleRight,
        FootRight,

        SpineShoulder,

        HandTipLeft,
        ThumbLeft,

        HandTipRight,
        ThumbRight,

        Count
    };

    enum class TrackingState {
        NotTracked,
        Inferred,
        Tracked
    };

    enum class HandState {
        Unknown,
        Open,
        Closed,
        Lasso
    };

    enum class Action {
        None,
        Pausing,
        Running,
        Sitting,
        Jumping,
        Laying
    };

    struct Joint {
        Vector3 position;
        Quaternion rotation;

        Vector3 velocity;           //m/s, same axes as position
        Vector3 acceleration;       //m/s^2, same axes as position
        float speed = 0.0f;         //length of velocity, m/s

        TrackingState trackingState = TrackingState::NotTracked;

        float positionConfidence = 0.0f;
        float rotationConfidence = 0.0f;
    };

    struct Hand {
        HandState state = HandState::Unknown;
        TrackingState trackingState = TrackingState::NotTracked;

        float confidence = 0.0f;
    };

    struct AxisLimit {
        float minDegrees = 0.0f;
        float maxDegrees = 0.0f;
    };

    struct JointConstraint {
        AxisLimit twist;
        AxisLimit flexExt;
        AxisLimit abdAdd;
    };

    struct BodyShapeConstraints {
        float minimumHeightM = 0.80f;
        float maximumHeightM = 2.60f;
        float minimumWidthM = 0.19f;
        float maximumWidthM = 1.30f;
        float maximumDepthM = 1.00f;
    };

    struct HeadShapeConstraints {
        float minimumWidthM = 0.12f;
        float maximumWidthM = 0.28f;

        float minimumHeightM = 0.10f;
        float maximumHeightM = 0.28f;

        float boxHeightM = 0.24f;

        float minimumShoulderToHeadRatio = 1.12f;

        float minimumBodyHeightM = 0.80f;
    };

    static const BodyShapeConstraints& GetBodyShapeConstraints();
    static const HeadShapeConstraints& GetHeadShapeConstraints();

    static const JointConstraint& JointConstraintFor(JointType joint);

    static Vector3 ClampToJointLimits(JointType joint, const Vector3& rotationEulerDegrees);

    Humanoid();
    virtual ~Humanoid();

    int GetID() const;
    bool IsTracked() const;

    const Joint& GetJoint(JointType joint) const;

    const Hand& GetLeftHand() const;
    const Hand& GetRightHand() const;

    Action GetAction() const;
    float GetActionConfidence() const;

    Vector3 GetVelocity() const;
    float GetSpeed() const;

    Vector3 GetAcceleration() const;

    bool HasGroundReference() const;
    float GetBottomAboveGroundMm() const;
    float GetCenterAboveGroundMm() const;
    float GetTopAboveGroundMm() const;

    void SetID(int newID);
    void SetTracked(bool tracked);

    void SetJoint(JointType joint, const Joint& data);

    void SetLeftHand(const Hand& hand);
    void SetRightHand(const Hand& hand);

    void SetAction(Action newAction, float confidence);

    void SetVelocity(Vector3 newVelocity);
    void SetSpeed(float newSpeed);

    void SetAcceleration(Vector3 newAcceleration);

    void SetGroundInfo(bool valid, float bottomAboveGroundMm,
                       float centerAboveGroundMm, float topAboveGroundMm);

private:
    int id = 0;
    bool isTracked = false;

    std::array<Joint, static_cast<std::size_t>(JointType::Count)> joints;

    Hand leftHand;
    Hand rightHand;

    Action action = Action::None;
    float actionConfidence = 0.0f;

    Vector3 velocity;
    float speed = 0.0f;

    Vector3 acceleration;

    bool groundReferenceValid = false;
    float bottomAboveGroundMm = 0.0f;
    float centerAboveGroundMm = 0.0f;
    float topAboveGroundMm = 0.0f;
};

#endif