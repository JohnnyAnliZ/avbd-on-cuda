#include "CudaHelpers.hpp"
#include "PhysicsSystem.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr float dt = 1.0f / 60.0f;

RigidBody box(vec3 position, vec3 velocity) {
    // Uniform unit-mass box with half-extents of 0.5 m.
    return {position, {0, 0, 0, 1}, velocity, {0, 0, 0}, 1.0f, {6, 6, 6}, {0.5f, 0.5f, 0.5f}};
}

float horizontal_speed(vec3 velocity) {
    return std::hypot(velocity.x, velocity.y);
}

bool equal(vec3 a, vec3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

void require_unchanged_floor(const RigidBody& initial, const RigidBody& actual) {
    const quat a = initial.orientation, b = actual.orientation;
    if (!equal(initial.position, actual.position) || !equal(initial.linearVelocity, actual.linearVelocity)
        || !equal(initial.angularVelocity, actual.angularVelocity)
        || a.x != b.x || a.y != b.y || a.z != b.z || a.w != b.w) {
        throw std::runtime_error("Static platform moved");
    }
}

struct Measure {
    float max_speed = 0.0f;
    float max_drift = 0.0f;
    float min_height = 0.0f;
};

Measure run(const std::vector<RigidBody>& initial, int steps, float mu) {
    const std::vector<mat4> transforms(initial.size(), mat4::identity());
    const AABB bounds{{-10, -10, -2}, {10, 10, 10}};
    PhysicsSystem physics;
    physics.initialize(initial.data(), transforms.data(), transforms.data(), initial.size(), false, &bounds, mu);
    Transform* output = nullptr;
    checkCudaErrors(cudaMalloc(reinterpret_cast<void**>(&output), initial.size() * sizeof(*output)));
    std::vector<RigidBody> bodies;
    try {
        for (int i = 0; i < steps; ++i) {
            physics.AVBD_step({}, mat4::identity(), output, dt);
            physics.read_bodies(bodies);
            require_unchanged_floor(initial[0], bodies[0]);
        }
    } catch (...) {
        cudaFree(output);
        throw;
    }
    checkCudaErrors(cudaFree(output));

    Measure result{0.0f, 0.0f, bodies[1].position.z};
    for (size_t i = 1; i < bodies.size(); ++i) {
        const float speed = horizontal_speed(bodies[i].linearVelocity);
        const float drift = horizontal_speed(bodies[i].position - initial[i].position);
        if (!std::isfinite(speed) || !std::isfinite(drift) || !std::isfinite(bodies[i].position.z)) {
            throw std::runtime_error("Nonfinite box state");
        }
        result.max_speed = std::max(result.max_speed, speed);
        result.max_drift = std::max(result.max_drift, drift);
        result.min_height = std::min(result.min_height, bodies[i].position.z);
    }
    return result;
}

void check(const char* scene, const std::vector<RigidBody>& initial, int steps) {
    const Measure baseline = run(initial, steps, 0.0f);
    const Measure friction = run(initial, steps, 0.6f);
    std::cout << scene << ", " << steps << " steps at 1/60 s\n"
              << "  mu=0   max horizontal speed=" << baseline.max_speed << " m/s, max drift=" << baseline.max_drift << " m\n"
              << "  mu=0.6 max horizontal speed=" << friction.max_speed << " m/s, max drift=" << friction.max_drift << " m\n";
    if (friction.max_speed >= 0.5f * baseline.max_speed || friction.max_drift >= 0.5f * baseline.max_drift) {
        throw std::runtime_error("Friction did not reduce speed and drift by at least half");
    }
    if (baseline.min_height < 0.4f || friction.min_height < 0.4f) {
        throw std::runtime_error("A box fell through the floor");
    }
}

} // namespace

int main() {
    const RigidBody floor{{0, 0, -0.2f}, {0, 0, 0, 1}, {0, 0, 0}, {0, 0, 0}, 0.0f, {0, 0, 0}, {10, 10, 0.2f}};
    try {
        check("Sliding box", {floor, box({0, 0, 0.5f}, {3, 0, 0})}, 120);
        check("Three-box stack", {floor, box({0, 0, 0.5f}, {0.6f, 0, 0}),
            box({0.015f, 0, 1.505f}, {0.6f, 0, 0}), box({0.03f, 0, 2.51f}, {0.6f, 0, 0})}, 240);
        std::cout << "Static floor position, orientation, and velocities stayed fixed at every step.\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
