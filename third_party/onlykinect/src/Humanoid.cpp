#include "Humanoid.h"

#include <algorithm>

Humanoid::Humanoid() {
}

Humanoid::~Humanoid() {
}

int Humanoid::GetID() const {
    return id;
}

bool Humanoid::IsTracked() const {
    return isTracked;
}

const Humanoid::Joint& Humanoid::GetJoint(JointType joint) const {
    return joints[static_cast<std::size_t>(joint)];
}

const Humanoid::Hand& Humanoid::GetLeftHand() const {
    return leftHand;
}

const Humanoid::Hand& Humanoid::GetRightHand() const {
    return rightHand;
}

Humanoid::Action Humanoid::GetAction() const {
    return action;
}

float Humanoid::GetActionConfidence() const {
    return actionConfidence;
}

Vector3 Humanoid::GetVelocity() const {
    return velocity;
}

float Humanoid::GetSpeed() const {
    return speed;
}

Vector3 Humanoid::GetAcceleration() const {
    return acceleration;
}

bool Humanoid::HasGroundReference() const {
    return groundReferenceValid;
}

float Humanoid::GetBottomAboveGroundMm() const {
    return bottomAboveGroundMm;
}

float Humanoid::GetCenterAboveGroundMm() const {
    return centerAboveGroundMm;
}

float Humanoid::GetTopAboveGroundMm() const {
    return topAboveGroundMm;
}

void Humanoid::SetID(int newID) {
    id = newID;
}

void Humanoid::SetTracked(bool tracked) {
    isTracked = tracked;
}

void Humanoid::SetJoint(JointType joint, const Joint& data) {
    joints[static_cast<std::size_t>(joint)] = data;
}

void Humanoid::SetLeftHand(const Hand& hand) {
    leftHand = hand;
}

void Humanoid::SetRightHand(const Hand& hand) {
    rightHand = hand;
}

void Humanoid::SetAction(Action newAction, float confidence) {
    action = newAction;
    actionConfidence = confidence;
}

void Humanoid::SetVelocity(Vector3 newVelocity) {
    velocity = newVelocity;
}

void Humanoid::SetSpeed(float newSpeed) {
    speed = newSpeed;
}

void Humanoid::SetAcceleration(Vector3 newAcceleration) {
    acceleration = newAcceleration;
}

void Humanoid::SetGroundInfo(bool valid, float newBottomAboveGroundMm,
                             float newCenterAboveGroundMm, float newTopAboveGroundMm) {
    groundReferenceValid = valid;
    bottomAboveGroundMm = newBottomAboveGroundMm;
    centerAboveGroundMm = newCenterAboveGroundMm;
    topAboveGroundMm = newTopAboveGroundMm;
}

namespace {

using JT = Humanoid::JointType;
using Limit = Humanoid::AxisLimit;
using Constraint = Humanoid::JointConstraint;
constexpr Constraint kNoRotation{ {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f} };
constexpr Constraint kSpineBase   = kNoRotation;
constexpr Constraint kSpineMid    {   {-25.0f, 25.0f},   {-30.0f, 45.0f},   {-25.0f, 25.0f} };
constexpr Constraint kSpineShoulder{   {-20.0f, 20.0f},   {-20.0f, 30.0f},   {-20.0f, 20.0f} };
constexpr Constraint kNeck         {   {-80.0f, 80.0f},   {-50.0f, 60.0f},   {-45.0f, 45.0f} };
constexpr Constraint kHead         {   {-20.0f, 20.0f},   {-15.0f, 15.0f},   {-15.0f, 15.0f} };
constexpr Constraint kShoulder {   {-70.0f, 90.0f},   {-60.0f, 180.0f},   {0.0f, 180.0f} };
constexpr Constraint kElbow {   {-85.0f, 90.0f},   {0.0f, 150.0f},   {0.0f, 0.0f} };
constexpr Constraint kWrist {   {0.0f, 0.0f},   {-80.0f, 70.0f},   {-20.0f, 30.0f} };
constexpr Constraint kHip {   {-40.0f, 45.0f},   {-20.0f, 120.0f},   {-30.0f, 45.0f} };
constexpr Constraint kKnee {   {-15.0f, 15.0f},   {-5.0f, 140.0f},   {0.0f, 0.0f} };
constexpr Constraint kAnkle {   {0.0f, 0.0f},   {-50.0f, 20.0f},   {-35.0f, 20.0f} };
constexpr Constraint kFoot {   {0.0f, 0.0f},   {-10.0f, 10.0f},   {-10.0f, 10.0f} };

}

const Humanoid::BodyShapeConstraints& Humanoid::GetBodyShapeConstraints() {
    static const BodyShapeConstraints constraints;
    return constraints;
}

const Humanoid::HeadShapeConstraints& Humanoid::GetHeadShapeConstraints() {
    static const HeadShapeConstraints constraints;
    return constraints;
}

const Humanoid::JointConstraint& Humanoid::JointConstraintFor(JointType joint) {
    switch (joint) {
        case JointType::SpineBase:     return kSpineBase;
        case JointType::SpineMid:      return kSpineMid;
        case JointType::SpineShoulder: return kSpineShoulder;
        case JointType::Neck:          return kNeck;
        case JointType::Head:          return kHead;

        case JointType::ShoulderLeft:
        case JointType::ShoulderRight: return kShoulder;

        case JointType::ElbowLeft:
        case JointType::ElbowRight:    return kElbow;

        case JointType::WristLeft:
        case JointType::WristRight:    return kWrist;

        case JointType::HipLeft:
        case JointType::HipRight:      return kHip;

        case JointType::KneeLeft:
        case JointType::KneeRight:     return kKnee;

        case JointType::AnkleLeft:
        case JointType::AnkleRight:    return kAnkle;

        case JointType::FootLeft:
        case JointType::FootRight:     return kFoot;
        case JointType::HandLeft:
        case JointType::HandRight:
        case JointType::HandTipLeft:
        case JointType::HandTipRight:
        case JointType::ThumbLeft:
        case JointType::ThumbRight:
        default:
            return kNoRotation;
    }
}

Vector3 Humanoid::ClampToJointLimits(JointType joint, const Vector3& rotationEulerDegrees) {
    const JointConstraint& limit = JointConstraintFor(joint);

    Vector3 clamped;
    clamped.x = std::clamp(rotationEulerDegrees.x, limit.twist.minDegrees, limit.twist.maxDegrees);
    clamped.y = std::clamp(rotationEulerDegrees.y, limit.flexExt.minDegrees, limit.flexExt.maxDegrees);
    clamped.z = std::clamp(rotationEulerDegrees.z, limit.abdAdd.minDegrees, limit.abdAdd.maxDegrees);
    return clamped;
}
