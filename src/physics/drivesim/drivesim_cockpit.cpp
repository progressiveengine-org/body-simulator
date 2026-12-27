// SPDX-License-Identifier: AGPL-3.0-only
/**
 * DriveSim vehicle presets, driving choreography, 20-DOF grips and cockpit hardware.
 *
 * Verbatim slice of `src/physics/drivesim_cockpit_ik.cpp` (presets, control choreography, finger grasp targets, cockpit hardware meshes).
 */
#include "physics/drivesim/drivesim_common.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "physics/drivesim_cockpit_ik.h"

namespace bs::physics {

namespace drivesim_detail {

void append_tube_prop(
    anatomy::ProceduralBoneMesh& m, const V3& a, const V3& b, float r0, float r1,
    anatomy::BoneMaterialKind mat_k, int segs){
  const V3 d = b - a;
  const float l = len3(d);
  if (l < 1e-4f) return;
  const V3 tang = d * (1.0f / l);
  const V3 ref = (std::fabs(tang.y) < 0.85f) ? V3{0.0f, 1.0f, 0.0f} : V3{1.0f, 0.0f, 0.0f};
  const V3 u = norm3(cross3(tang, ref));
  const V3 v = norm3(cross3(tang, u));
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int ring = 0; ring < 2; ++ring) {
    const V3 c = (ring == 0) ? a : b;
    const float r = (ring == 0) ? r0 : r1;
    for (int i = 0; i < segs; ++i) {
      const float ang = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(segs);
      const V3 n = u * std::cos(ang) + v * std::sin(ang);
      const V3 p = c + n * r;
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(n.x);   m.normals.push_back(n.y);   m.normals.push_back(n.z);
      m.vertex_ao.push_back(228u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
  }
  for (int i = 0; i < segs; ++i) {
    const int j = (i + 1) % segs;
    const uint32_t i0 = base + static_cast<uint32_t>(i);
    const uint32_t i1 = base + static_cast<uint32_t>(j);
    const uint32_t i2 = base + static_cast<uint32_t>(segs + i);
    const uint32_t i3 = base + static_cast<uint32_t>(segs + j);
    m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
    m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
  }
  const uint32_t c0 = static_cast<uint32_t>(m.positions.size() / 3u);
  m.positions.push_back(a.x); m.positions.push_back(a.y); m.positions.push_back(a.z);
  m.normals.push_back(-tang.x); m.normals.push_back(-tang.y); m.normals.push_back(-tang.z);
  m.vertex_ao.push_back(220u); m.vertex_joint_id.push_back(0u); m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
  const uint32_t c1 = c0 + 1u;
  m.positions.push_back(b.x); m.positions.push_back(b.y); m.positions.push_back(b.z);
  m.normals.push_back(tang.x); m.normals.push_back(tang.y); m.normals.push_back(tang.z);
  m.vertex_ao.push_back(220u); m.vertex_joint_id.push_back(0u); m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
  for (int i = 0; i < segs; ++i) {
    const int j = (i + 1) % segs;
    m.indices.push_back(c0); m.indices.push_back(base + static_cast<uint32_t>(j)); m.indices.push_back(base + static_cast<uint32_t>(i));
    m.indices.push_back(c1); m.indices.push_back(base + static_cast<uint32_t>(segs + i)); m.indices.push_back(base + static_cast<uint32_t>(segs + j));
  }
}

void append_sphere_prop(
    anatomy::ProceduralBoneMesh& m, const V3& ctr, float rad, anatomy::BoneMaterialKind mat_k) {
  constexpr int kLat = 10, kLon = 14;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int la = 0; la <= kLat; ++la) {
    const float phi = -0.5f * kPi + kPi * static_cast<float>(la) / static_cast<float>(kLat);
    const float cp = std::cos(phi), sp = std::sin(phi);
    for (int lo = 0; lo < kLon; ++lo) {
      const float th = 2.0f * kPi * static_cast<float>(lo) / static_cast<float>(kLon);
      const V3 n{cp * std::cos(th), sp, cp * std::sin(th)};
      const V3 p = ctr + n * rad;
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(n.x);   m.normals.push_back(n.y);   m.normals.push_back(n.z);
      m.vertex_ao.push_back(235u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
  }
  for (int la = 0; la < kLat; ++la) {
    for (int lo = 0; lo < kLon; ++lo) {
      const int ln = (lo + 1) % kLon;
      const uint32_t i0 = base + static_cast<uint32_t>(la * kLon + lo);
      const uint32_t i1 = base + static_cast<uint32_t>(la * kLon + ln);
      const uint32_t i2 = base + static_cast<uint32_t>((la + 1) * kLon + lo);
      const uint32_t i3 = base + static_cast<uint32_t>((la + 1) * kLon + ln);
      m.indices.push_back(i0); m.indices.push_back(i2); m.indices.push_back(i1);
      m.indices.push_back(i1); m.indices.push_back(i2); m.indices.push_back(i3);
    }
  }
}

void append_torus_prop(
    anatomy::ProceduralBoneMesh& m, const V3& hub, const V3& w_right, const V3& w_up, const V3& w_axis,
    float R, float r, anatomy::BoneMaterialKind mat_k) {
  constexpr int kMaj = 56, kMin = 16;
  const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
  for (int i = 0; i < kMaj; ++i) {
    const float th = 2.0f * kPi * static_cast<float>(i) / static_cast<float>(kMaj);
    const V3 rad_d = w_right * std::cos(th) + w_up * std::sin(th);
    const V3 ring_c = hub + rad_d * R;
    for (int j = 0; j < kMin; ++j) {
      const float ph = 2.0f * kPi * static_cast<float>(j) / static_cast<float>(kMin);
      const V3 n = rad_d * std::cos(ph) + w_axis * std::sin(ph);
      const V3 p = ring_c + n * r;
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(n.x);   m.normals.push_back(n.y);   m.normals.push_back(n.z);
      m.vertex_ao.push_back(230u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
  }
  for (int i = 0; i < kMaj; ++i) {
    const int in = (i + 1) % kMaj;
    for (int j = 0; j < kMin; ++j) {
      const int jn = (j + 1) % kMin;
      const uint32_t i0 = base + static_cast<uint32_t>(i * kMin + j);
      const uint32_t i1 = base + static_cast<uint32_t>(in * kMin + j);
      const uint32_t i2 = base + static_cast<uint32_t>(i * kMin + jn);
      const uint32_t i3 = base + static_cast<uint32_t>(in * kMin + jn);
      m.indices.push_back(i0); m.indices.push_back(i1); m.indices.push_back(i2);
      m.indices.push_back(i1); m.indices.push_back(i3); m.indices.push_back(i2);
    }
  }
}

void append_box_prop(
    anatomy::ProceduralBoneMesh& m, const V3& ctr, const V3& ax, const V3& ay, const V3& az,
    float hx, float hy, float hz, anatomy::BoneMaterialKind mat_k) {
  const V3 corners[8] = {
      ctr - ax * hx - ay * hy - az * hz, ctr + ax * hx - ay * hy - az * hz,
      ctr + ax * hx + ay * hy - az * hz, ctr - ax * hx + ay * hy - az * hz,
      ctr - ax * hx - ay * hy + az * hz, ctr + ax * hx - ay * hy + az * hz,
      ctr + ax * hx + ay * hy + az * hz, ctr - ax * hx + ay * hy + az * hz,
  };
  const int faces[6][4] = {
      {4, 5, 6, 7}, {1, 0, 3, 2}, {5, 1, 2, 6}, {0, 4, 7, 3}, {7, 6, 2, 3}, {0, 1, 5, 4},
  };
  const V3 fnorms[6] = {az, az * -1.0f, ax, ax * -1.0f, ay, ay * -1.0f};
  for (int f = 0; f < 6; ++f) {
    const uint32_t base = static_cast<uint32_t>(m.positions.size() / 3u);
    for (int k = 0; k < 4; ++k) {
      const V3& p = corners[faces[f][k]];
      m.positions.push_back(p.x); m.positions.push_back(p.y); m.positions.push_back(p.z);
      m.normals.push_back(fnorms[f].x); m.normals.push_back(fnorms[f].y); m.normals.push_back(fnorms[f].z);
      m.vertex_ao.push_back(228u);
      m.vertex_joint_id.push_back(0u);
      m.vertex_material.push_back(static_cast<uint8_t>(mat_k));
    }
    m.indices.push_back(base + 0u); m.indices.push_back(base + 1u); m.indices.push_back(base + 2u);
    m.indices.push_back(base + 0u); m.indices.push_back(base + 2u); m.indices.push_back(base + 3u);
  }
}

std::string to_lower_ascii(std::string_view s) {
  std::string o;
  o.reserve(s.size());
  for (char c : s) o.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  return o;
}

}  // namespace drivesim_detail

using namespace drivesim_detail;

CockpitSpec make_vehicle_cockpit_preset(VehiclePresetKind preset) noexcept {
  CockpitSpec c{};
  c.preset = preset;
  switch (preset) {
    case VehiclePresetKind::CompactCar:
      c.steering_kind = SteeringControlKind::CircularWheel;
      c.shifter_kind = ShifterControlKind::FloorHPattern;
      c.pedal_layout = PedalLayoutKind::ThreePedalHanging;
      c.backrest_recline_deg = 15.0f;
      c.hip_straddle_splay_deg = 11.0f;
      c.wheel_radius_m = 0.175f;  // 350 mm compact hatchback wheel
      c.rim_tube_radius_m = 0.017f;
      c.wheel_tilt_deg = 22.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.42f, 0.36f};
      c.shifter_rel_pelvis_m = {-0.26f, 0.19f, 0.34f};
      c.shifter_stalk_len_m = 0.16f;
      c.pedals_rel_pelvis_m = {0.0f, -0.32f, 0.64f};
      c.pedal_spacing_m = 0.115f;
      break;
    case VehiclePresetKind::CityBus:
      c.steering_kind = SteeringControlKind::CircularWheel;
      c.shifter_kind = ShifterControlKind::FloorTallBusLever;
      c.pedal_layout = PedalLayoutKind::BusFloorHinged;
      c.backrest_recline_deg = 6.0f;   // Upright commercial bus driver posture
      c.hip_straddle_splay_deg = 13.0f;
      c.wheel_radius_m = 0.215f;       // Giant 430 mm commercial bus steering wheel!
      c.rim_tube_radius_m = 0.019f;
      c.wheel_tilt_deg = 52.0f;        // Classic flat city bus wheel tilt (clear of ribs & thighs!)
      c.wheel_rel_pelvis_m = {0.0f, 0.37f, 0.33f};
      c.shifter_rel_pelvis_m = {-0.26f, 0.24f, 0.28f};
      c.shifter_stalk_len_m = 0.44f;   // Tall floor-mounted bus gear lever
      c.pedals_rel_pelvis_m = {0.0f, -0.39f, 0.56f};
      c.pedal_spacing_m = 0.145f;
      break;
    case VehiclePresetKind::Motorcycle:
      c.steering_kind = SteeringControlKind::Handlebars;
      c.shifter_kind = ShifterControlKind::FootToeLever;
      c.pedal_layout = PedalLayoutKind::MotorcyclePegs;
      c.backrest_recline_deg = -22.0f;  // Natural sport-streetbike forward rider torso tuck!
      c.hip_straddle_splay_deg = 25.0f; // Straddling motorcycle fuel tank!
      c.wheel_radius_m = 0.16f;
      c.rim_tube_radius_m = 0.017f;
      c.handlebar_half_width_m = 0.32f; // 640 mm streetfighter / sport-touring bars
      c.handlebar_sweep_deg = 16.0f;
      c.handlebar_drop_deg = 6.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.36f, 0.44f};   // Chest-level bars for straight neutral wrists!
      c.pedals_rel_pelvis_m = {0.0f, -0.36f, 0.12f}; // Rearset pegs underneath rider hips!
      c.pedal_spacing_m = 0.22f;
      break;
    case VehiclePresetKind::FormulaGT:
      c.steering_kind = SteeringControlKind::ButterflyYoke;
      c.shifter_kind = ShifterControlKind::WheelPaddles;
      c.pedal_layout = PedalLayoutKind::TwoPedalAutomatic;
      c.backrest_recline_deg = 30.0f;   // Deeply reclined Formula/GT racing tub
      c.hip_straddle_splay_deg = 9.0f;
      c.wheel_radius_m = 0.145f;        // Compact 290 mm F1/GT butterfly yoke!
      c.rim_tube_radius_m = 0.016f;
      c.wheel_tilt_deg = 14.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.39f, 0.29f};
      c.pedals_rel_pelvis_m = {0.0f, -0.14f, 0.70f};  // High raised racing pedal box!
      c.pedal_spacing_m = 0.120f;
      break;
    case VehiclePresetKind::RallySequential:
      c.steering_kind = SteeringControlKind::CircularWheel;
      c.shifter_kind = ShifterControlKind::SequentialRallyStick;
      c.pedal_layout = PedalLayoutKind::ThreePedalHanging;
      c.backrest_recline_deg = 12.0f;
      c.hip_straddle_splay_deg = 12.0f;
      c.wheel_radius_m = 0.165f;        // 330 mm deep-dish rally wheel
      c.rim_tube_radius_m = 0.017f;
      c.wheel_tilt_deg = 17.0f;
      c.wheel_rel_pelvis_m = {0.0f, 0.42f, 0.35f};
      c.shifter_rel_pelvis_m = {-0.23f, 0.34f, 0.35f};  // High close-to-wheel sequential rally lever!
      c.shifter_stalk_len_m = 0.34f;
      c.pedals_rel_pelvis_m = {0.0f, -0.30f, 0.65f};
      c.pedal_spacing_m = 0.105f;
      break;
  }
  return c;
}

VehiclePresetKind parse_vehicle_preset(std::string_view token) noexcept {
  const std::string t = to_lower_ascii(token);
  if (t.find("bus") != std::string::npos || t.find("truck") != std::string::npos) return VehiclePresetKind::CityBus;
  if (t.find("moto") != std::string::npos || t.find("bike") != std::string::npos || t.find("cycle") != std::string::npos) {
    return VehiclePresetKind::Motorcycle;
  }
  if (t.find("f1") != std::string::npos || t.find("form") != std::string::npos || t.find("gt") != std::string::npos ||
      t.find("yoke") != std::string::npos) {
    return VehiclePresetKind::FormulaGT;
  }
  if (t.find("rally") != std::string::npos || t.find("seq") != std::string::npos) return VehiclePresetKind::RallySequential;
  return VehiclePresetKind::CompactCar;
}

DriveSimControlInputs evaluate_drivesim_animation_inputs(VehiclePresetKind preset, float t_sec) noexcept {
  DriveSimControlInputs inp{};
  auto smooth01 = [](float a, float b, float x) {
    const float u = std::clamp((x - a) / std::max(1e-4f, b - a), 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
  };

  switch (preset) {
    case VehiclePresetKind::CompactCar: {
      // 12-second city drive loop: corner left -> turn signal -> clutch + shift 2->3 -> corner right -> brake!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 12.0f);
      inp.steer_angle_deg = 165.0f * std::sin(cyc * (2.0f * kPi / 12.0f)) + 45.0f * std::sin(cyc * (4.0f * kPi / 12.0f));
      const float sh_in  = smooth01(2.6f, 3.2f, cyc) * (1.0f - smooth01(4.3f, 4.9f, cyc));
      const float sh_in2 = smooth01(8.2f, 8.8f, cyc) * (1.0f - smooth01(9.7f, 10.3f, cyc));
      inp.shifting_blend_01 = std::max(sh_in, sh_in2);
      inp.gear = (cyc < 3.7f) ? GearSelector::Gear2 : ((cyc < 9.2f) ? GearSelector::Gear3 : GearSelector::Gear4);
      inp.clutch_01 = std::clamp(inp.shifting_blend_01 * 1.15f, 0.0f, 1.0f);
      inp.brake_01 = smooth01(5.4f, 6.0f, cyc) * (1.0f - smooth01(6.8f, 7.5f, cyc));
      inp.throttle_01 = std::clamp((1.0f - inp.clutch_01) * (1.0f - inp.brake_01) * (0.35f + 0.35f * std::sin(cyc)), 0.0f, 0.9f);
      inp.turn_signal = (cyc > 0.6f && cyc < 2.2f) ? -1 : ((cyc > 6.8f && cyc < 8.0f) ? 1 : 0);
      break;
    }
    case VehiclePresetKind::CityBus: {
      // 14-second sweeping bus intersection turns (-320..+320 deg hand-over-hand) + tall bus gear shift + wide pedals!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 14.0f);
      inp.steer_angle_deg = 290.0f * std::sin(cyc * (2.0f * kPi / 14.0f));
      inp.shifting_blend_01 = smooth01(5.6f, 6.4f, cyc) * (1.0f - smooth01(7.8f, 8.6f, cyc));
      inp.gear = (cyc < 7.0f) ? GearSelector::Gear2 : GearSelector::Gear3;
      inp.clutch_01 = std::clamp(inp.shifting_blend_01 * 1.1f, 0.0f, 1.0f);
      inp.brake_01 = smooth01(10.5f, 11.4f, cyc) * (1.0f - smooth01(12.6f, 13.5f, cyc));
      inp.throttle_01 = std::clamp((1.0f - inp.clutch_01) * (1.0f - inp.brake_01) * 0.55f, 0.0f, 0.85f);
      inp.turn_signal = (cyc > 1.0f && cyc < 3.4f) ? -1 : 0;
      break;
    }
    case VehiclePresetKind::Motorcycle: {
      // 10-second canyon lean & throttle roll: lean left/right, counter-steer yaw, clutch+toe upshift, front brake pull!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 10.0f);
      const float s = std::sin(cyc * (2.0f * kPi / 10.0f));
      inp.rider_lean_deg = 16.0f * s;
      inp.steer_angle_deg = 14.0f * s;
      inp.clutch_01 = smooth01(3.8f, 4.2f, cyc) * (1.0f - smooth01(4.7f, 5.1f, cyc));
      inp.shifting_blend_01 = inp.clutch_01;
      inp.brake_01 = smooth01(7.0f, 7.6f, cyc) * (1.0f - smooth01(8.5f, 9.1f, cyc));
      inp.throttle_01 = std::clamp((1.0f - inp.brake_01) * (1.0f - inp.clutch_01) * (0.45f + 0.45f * std::cos(cyc * 1.2f)), 0.0f, 0.95f);
      break;
    }
    case VehiclePresetKind::FormulaGT: {
      // 8-second rapid chicane steering + crisp fingertip paddle upshift/downshift + 2-pedal left-foot braking!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 8.0f);
      inp.steer_angle_deg = 95.0f * std::sin(cyc * (2.0f * kPi / 8.0f)) + 30.0f * std::sin(cyc * (4.0f * kPi / 8.0f));
      inp.shifting_blend_01 = smooth01(2.2f, 2.5f, cyc) * (1.0f - smooth01(2.8f, 3.1f, cyc));
      inp.brake_01 = smooth01(4.2f, 4.7f, cyc) * (1.0f - smooth01(5.6f, 6.2f, cyc));
      inp.throttle_01 = std::clamp(1.0f - inp.brake_01, 0.0f, 1.0f);
      inp.clutch_01 = 0.0f;
      break;
    }
    case VehiclePresetKind::RallySequential: {
      // 9-second gravel stage: rapid steering corrections + crisp sequential stick pull/push!
      const float cyc = std::fmod(std::max(0.0f, t_sec), 9.0f);
      inp.steer_angle_deg = 190.0f * std::sin(cyc * (2.0f * kPi / 9.0f));
      const float pull_u = smooth01(2.4f, 2.8f, cyc) * (1.0f - smooth01(3.4f, 3.8f, cyc));
      const float push_d = smooth01(6.2f, 6.6f, cyc) * (1.0f - smooth01(7.2f, 7.6f, cyc));
      inp.shifting_blend_01 = std::max(pull_u, push_d);
      inp.sequential_pull = (pull_u > 0.25f) ? 1 : ((push_d > 0.25f) ? -1 : 0);
      inp.clutch_01 = push_d * 0.85f;
      inp.brake_01 = push_d * 0.70f;
      inp.throttle_01 = std::clamp((1.0f - inp.brake_01) * 0.85f, 0.0f, 1.0f);
      break;
    }
  }
  return inp;
}

HandArticulation20DOF evaluate_hand_grip_20dof(
    HandGripKind grip, float closure_01, int stalk_dir) noexcept {
  HandArticulation20DOF h{};
  h.grip = grip;
  const float c = std::clamp(closure_01, 0.0f, 1.0f);
  h.grip_closure_01 = c;

  switch (grip) {
    case HandGripKind::OpenRelaxed:
      h.thumb_deg = {12.0f, 20.0f, 10.0f, 8.0f};
      h.fingers_deg = {{{14.0f, 18.0f, 10.0f, 4.0f}, {16.0f, 20.0f, 10.0f, 0.0f},
                        {18.0f, 22.0f, 12.0f, -3.0f}, {20.0f, 24.0f, 14.0f, -6.0f}}};
      h.wrist_pronation_deg = 0.0f;
      h.estimated_grip_force_n = 0.0f;
      break;
    case HandGripKind::SteeringWheelRimGrip:
      // Deep full-cylinder wrap around 32-38 mm rim: fingers curl 72/82/48 deg around rim + opposed thumb locks over!
      h.thumb_deg = {48.0f * c, 36.0f * c, 38.0f * c, 32.0f * c};
      h.fingers_deg = {{{68.0f * c, 80.0f * c, 46.0f * c,  2.0f},
                        {72.0f * c, 84.0f * c, 48.0f * c,  0.0f},
                        {74.0f * c, 84.0f * c, 50.0f * c, -2.0f},
                        {76.0f * c, 82.0f * c, 50.0f * c, -4.0f}}};
      h.wrist_pronation_deg = 22.0f;
      h.estimated_grip_force_n = 92.0f * c;
      break;
    case HandGripKind::HandlebarGrip:
      // Tight motorcycle throttle/grip power wrap (34 mm bar)
      h.thumb_deg = {52.0f * c, 34.0f * c, 42.0f * c, 34.0f * c};
      h.fingers_deg = {{{74.0f * c, 86.0f * c, 50.0f * c,  1.0f},
                        {76.0f * c, 88.0f * c, 52.0f * c,  0.0f},
                        {78.0f * c, 88.0f * c, 52.0f * c, -1.0f},
                        {78.0f * c, 86.0f * c, 50.0f * c, -3.0f}}};
      h.wrist_pronation_deg = 78.0f;
      h.estimated_grip_force_n = 115.0f * c;
      break;
    case HandGripKind::HandlebarLeverPull:
      // Authentic 2-finger motorcycle brake/clutch squeeze: gentle ergonomic arc over grip onto lever!
      h.thumb_deg = {50.0f, 34.0f, 40.0f, 32.0f};
      h.fingers_deg = {{{24.0f + 14.0f * c, 32.0f + 18.0f * c, 22.0f + 12.0f * c,  1.5f},
                        {26.0f + 14.0f * c, 34.0f + 18.0f * c, 24.0f + 12.0f * c,  0.5f},
                        {76.0f,             86.0f,             44.0f,             -1.0f},
                        {78.0f,             84.0f,             42.0f,             -2.0f}}};
      h.wrist_pronation_deg = 78.0f;
      h.estimated_grip_force_n = 78.0f * (0.4f + 0.6f * c);
      break;
    case HandGripKind::GearKnobPalmGrip:
      // Spherical 50 mm gear knob cupped firmly in palm with close, natural finger drape around sphere!
      h.thumb_deg = {50.0f * c, 40.0f * c, 32.0f * c, 26.0f * c};
      h.fingers_deg = {{{48.0f * c, 54.0f * c, 28.0f * c,  3.5f},
                        {52.0f * c, 56.0f * c, 30.0f * c,  1.0f},
                        {54.0f * c, 56.0f * c, 28.0f * c, -1.5f},
                        {54.0f * c, 52.0f * c, 24.0f * c, -3.5f}}};
      h.wrist_pronation_deg = 68.0f;
      h.estimated_grip_force_n = 62.0f * c;
      break;
    case HandGripKind::SequentialStickGrip:
      // Tight vertical cylindrical grasp on tall sequential rally lever
      h.thumb_deg = {52.0f * c, 36.0f * c, 40.0f * c, 32.0f * c};
      h.fingers_deg = {{{72.0f * c, 82.0f * c, 46.0f * c,  2.0f},
                        {74.0f * c, 84.0f * c, 48.0f * c,  0.0f},
                        {76.0f * c, 84.0f * c, 48.0f * c, -2.0f},
                        {78.0f * c, 82.0f * c, 48.0f * c, -4.0f}}};
      h.wrist_pronation_deg = 12.0f;
      h.estimated_grip_force_n = 110.0f * c;
      break;
    case HandGripKind::StalkFingerFlick: {
      const float flick = (stalk_dir > 0) ? -12.0f : ((stalk_dir < 0) ? 16.0f : 0.0f);
      h.thumb_deg = {46.0f, 34.0f, 34.0f, 26.0f};
      h.fingers_deg = {{{14.0f + flick, 20.0f, 12.0f,  5.0f},
                        {18.0f + flick, 22.0f, 14.0f,  2.0f},
                        {72.0f,         82.0f, 48.0f, -2.0f},
                        {76.0f,         84.0f, 50.0f, -4.0f}}};
      h.wrist_pronation_deg = 18.0f;
      h.estimated_grip_force_n = 38.0f;
      break;
    }
    case HandGripKind::PaddleShiftPull:
      // F1/GT fingertip paddle pull: Middle & Ring fingers pull behind-wheel paddle while Thumb+Index+Pinky grip yoke!
      h.thumb_deg = {46.0f, 34.0f, 34.0f, 26.0f};
      h.fingers_deg = {{{66.0f,            76.0f,            44.0f,  2.0f},
                        {34.0f + 26.0f*c,  44.0f + 24.0f*c,  28.0f,  0.0f},
                        {36.0f + 26.0f*c,  46.0f + 24.0f*c,  30.0f, -2.0f},
                        {72.0f,            80.0f,            46.0f, -4.0f}}};
      h.wrist_pronation_deg = 14.0f;
      h.estimated_grip_force_n = 68.0f;
      break;
    case HandGripKind::PowerFist:
      h.thumb_deg = {56.0f * c, 24.0f, 52.0f * c, 58.0f * c};
      h.fingers_deg = {{{84.0f * c, 96.0f * c, 66.0f * c,  0.0f},
                        {86.0f * c, 98.0f * c, 68.0f * c,  0.0f},
                        {86.0f * c, 98.0f * c, 68.0f * c,  0.0f},
                        {88.0f * c, 96.0f * c, 66.0f * c,  0.0f}}};
      h.wrist_pronation_deg = 35.0f;
      h.estimated_grip_force_n = 320.0f * c;
      break;
    case HandGripKind::PrecisionPinch:
      h.thumb_deg = {58.0f * c, 36.0f, 28.0f * c, 34.0f * c};
      h.fingers_deg = {{{48.0f * c, 54.0f * c, 38.0f * c,  2.0f},
                        {28.0f * c, 34.0f * c, 20.0f * c, -2.0f},
                        {22.0f * c, 26.0f * c, 14.0f * c, -4.0f},
                        {20.0f * c, 24.0f * c, 12.0f * c, -6.0f}}};
      h.wrist_pronation_deg = 18.0f;
      h.estimated_grip_force_n = 48.0f * c;
      break;
  }
  return h;
}

anatomy::ProceduralBoneMesh build_drivesim_cockpit_props_mesh(
    const anatomy::SkeletonRig& rig,
    const CockpitSpec& cockpit,
    const DriveSimControlInputs& inputs,
    float floor_shift_y_m) {
  anatomy::ProceduralBoneMesh m{};
  m.fma_id = "DriveSim:CockpitProps";
  m.name = "DriveSim_CockpitHardware";
  m.material = anatomy::BoneMaterialKind::CobaltChromeAlloy;
  m.hounsfield_units = 4500.0f;
  m.represented_bone_count = 0u;

  const auto& p0 = rig.joints[0].pivot;
  const float st_rad = -std::clamp(inputs.steer_angle_deg, -540.0f, 540.0f) * kDeg2Rad;

  // 1. Steering Hardware (Circular Car/Bus Wheel, F1/GT Butterfly Yoke, or Sleek Motorcycle Handlebars + Levers!)
  if (cockpit.steering_kind == SteeringControlKind::Handlebars) {
    V3 stem, grip_l, grip_r, bar_l, bar_r, fork_ax;
    eval_motorcycle_bars(rig, cockpit, inputs, floor_shift_y_m, stem, grip_l, grip_r, bar_l, bar_r, fork_ax);
    const float hw = std::clamp(cockpit.handlebar_half_width_m, 0.22f, 0.44f);
    const V3 bar_end_l = stem + bar_l * hw;
    const V3 bar_end_r = stem + bar_r * hw;
    const V3 grip_in_l = stem + bar_l * (hw * 0.62f);
    const V3 grip_in_r = stem + bar_r * (hw * 0.62f);

    // Sleek Motorcycle Triple-Clamp Crown + Lower Bridge + Twin Fork Stanchions (no 3rd center pipe below bridge!)
    const V3 fork_lat = norm3(cross3(fork_ax, V3{0.0f, 0.0f, 1.0f}));
    const V3 lower_crown = stem - fork_ax * 0.115f;
    append_tube_prop(m, stem + fork_ax * 0.012f, lower_crown, 0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, stem + fork_lat * 0.088f, stem - fork_lat * 0.088f, 0.012f, 0.012f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 10);
    append_tube_prop(m, lower_crown + fork_lat * 0.088f, lower_crown - fork_lat * 0.088f, 0.011f, 0.011f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 10);
    append_tube_prop(m, stem + fork_lat * 0.088f + fork_ax * 0.012f, stem + fork_lat * 0.088f - fork_ax * 0.28f,
                     0.0125f, 0.0125f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, stem - fork_lat * 0.088f + fork_ax * 0.012f, stem - fork_lat * 0.088f - fork_ax * 0.28f,
                     0.0125f, 0.0125f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);

    // Chrome inner clip-on bars + flanged anodized grips
    append_tube_prop(m, stem, grip_in_l, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, stem, grip_in_r, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, grip_in_l, bar_end_l, cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    append_tube_prop(m, grip_in_r, bar_end_r, cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    append_sphere_prop(m, bar_end_l, cockpit.rim_tube_radius_m * 0.92f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
    append_sphere_prop(m, bar_end_r, cockpit.rim_tube_radius_m * 0.92f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

    // Articulated Left Clutch Lever & Right Front Brake Lever positioned cleanly IN FRONT (+Z) of grips!
    const V3 fwd_l = norm3(cross3(bar_l, V3{0.0f, 1.0f, 0.0f}));
    const V3 fwd_r = norm3(cross3(V3{0.0f, 1.0f, 0.0f}, bar_r));
    const float cl_pull = std::clamp(inputs.clutch_01, 0.0f, 1.0f);
    const float br_pull = std::clamp(inputs.brake_01, 0.0f, 1.0f);
    V3 cl_piv{}, cl_tip{}, br_piv{}, br_tip{};
    eval_motorcycle_lever(grip_in_l, grip_l, bar_l, fwd_l, cl_pull, cl_piv, cl_tip);
    append_tube_prop(m, cl_piv, cl_tip, 0.0050f, 0.0042f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_sphere_prop(m, cl_tip, 0.0056f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

    eval_motorcycle_lever(grip_in_r, grip_r, bar_r, fwd_r, br_pull, br_piv, br_tip);
    append_tube_prop(m, br_piv, br_tip, 0.0050f, 0.0042f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_sphere_prop(m, br_tip, 0.0056f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
  } else {
    V3 hub, w_right, w_up, w_axis;
    eval_wheel_frame(rig, cockpit, floor_shift_y_m, hub, w_right, w_up, w_axis);
    const V3 r_rot = w_right * std::cos(st_rad) + w_up * std::sin(st_rad);
    const V3 u_rot = w_right * (-std::sin(st_rad)) + w_up * std::cos(st_rad);

    if (cockpit.steering_kind == SteeringControlKind::ButterflyYoke) {
      const float R = cockpit.wheel_radius_m;
      const float hg = R * 0.62f;
      append_tube_prop(m, hub + r_rot * R - u_rot * hg, hub + r_rot * R + u_rot * hg,
                       cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
      append_tube_prop(m, hub - r_rot * R - u_rot * hg, hub - r_rot * R + u_rot * hg,
                       cockpit.rim_tube_radius_m, cockpit.rim_tube_radius_m, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
      append_tube_prop(m, hub + r_rot * R + u_rot * (hg * 0.85f), hub - r_rot * R + u_rot * (hg * 0.85f),
                       0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      append_tube_prop(m, hub + r_rot * R - u_rot * (hg * 0.85f), hub - r_rot * R - u_rot * (hg * 0.85f),
                       0.011f, 0.011f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      append_box_prop(m, hub + w_axis * 0.014f, r_rot, u_rot, w_axis, R * 0.56f, hg * 0.58f, 0.012f, anatomy::BoneMaterialKind::CobaltChromeAlloy);
      const float pad_pull = std::clamp(inputs.shifting_blend_01, 0.0f, 1.0f);
      const V3 pad_l = hub + r_rot * (R * 0.72f) + w_axis * 0.032f;
      const V3 pad_r = hub - r_rot * (R * 0.72f) + w_axis * (0.032f - 0.010f * pad_pull);
      append_box_prop(m, pad_l, r_rot, u_rot, w_axis, 0.022f, 0.036f, 0.004f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
      append_box_prop(m, pad_r, r_rot, u_rot, w_axis, 0.022f, 0.036f, 0.004f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    } else {
      // Circular Car / Compact / City Bus / Rally Wheel with realistically dished recessed hub & spokes!
      // Recessing the hub +22 mm forward (+w_axis) gives full thumb & fingertip clearance at 9 & 3 o'clock!
      append_torus_prop(m, hub, w_right, w_up, w_axis, cockpit.wheel_radius_m, cockpit.rim_tube_radius_m,
                        anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
      const V3 dish_hub = hub + w_axis * 0.024f;
      const std::array<float, 3> spoke_a = {-0.14f, kPi + 0.14f, -0.5f * kPi};  // Slightly low-swept 3-spoke sport geometry
      for (float a : spoke_a) {
        const V3 dir = w_right * std::cos(a + st_rad) + w_up * std::sin(a + st_rad);
        append_tube_prop(m, dish_hub + dir * 0.028f, hub + dir * (cockpit.wheel_radius_m - 0.012f) + w_axis * 0.006f,
                         0.011f, 0.0085f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      }
      append_sphere_prop(m, hub + u_rot * cockpit.wheel_radius_m, cockpit.rim_tube_radius_m * 1.12f,
                         anatomy::BoneMaterialKind::CobaltChromeAlloy);
      append_sphere_prop(m, dish_hub, 0.036f, anatomy::BoneMaterialKind::CobaltChromeAlloy);

      // Column Turn-Signal & Wiper Stalks (behind the dished hub)
      const V3 stalk_base = dish_hub + w_axis * 0.068f;
      const float sig_ang = static_cast<float>(std::clamp(inputs.turn_signal, -1, 1)) * 16.0f * kDeg2Rad;
      const V3 sig_dir = norm3(w_right * std::cos(sig_ang) + w_up * std::sin(sig_ang) - w_axis * 0.12f);
      append_tube_prop(m, stalk_base + w_right * 0.026f, stalk_base + sig_dir * (cockpit.wheel_radius_m * 0.78f),
                       0.0055f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
      append_tube_prop(m, stalk_base - w_right * 0.026f, stalk_base - w_right * (cockpit.wheel_radius_m * 0.72f) - w_axis * 0.02f,
                       0.0055f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    }
    append_tube_prop(m, hub + w_axis * 0.038f, hub + w_axis * 0.34f, 0.023f, 0.027f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 12);
  }

  // 2. Shifter Hardware
  if (cockpit.shifter_kind == ShifterControlKind::FloorHPattern ||
      cockpit.shifter_kind == ShifterControlKind::FloorTallBusLever ||
      cockpit.shifter_kind == ShifterControlKind::SequentialRallyStick) {
    const float sh_x = cockpit.right_hand_drive ? -cockpit.shifter_rel_pelvis_m[0] : cockpit.shifter_rel_pelvis_m[0];
    const V3 sh_base{p0[0] + sh_x,
                     p0[1] + cockpit.shifter_rel_pelvis_m[1] + floor_shift_y_m - cockpit.shifter_stalk_len_m,
                     p0[2] + cockpit.shifter_rel_pelvis_m[2]};
    const V3 g_off = gear_gate_offset(inputs.gear, cockpit.shifter_kind, inputs.sequential_pull);
    const V3 sh_knob{p0[0] + sh_x + g_off.x,
                     p0[1] + cockpit.shifter_rel_pelvis_m[1] + floor_shift_y_m + g_off.y,
                     p0[2] + cockpit.shifter_rel_pelvis_m[2] + g_off.z};
    append_tube_prop(m, sh_base, sh_knob, 0.009f, 0.007f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    if (cockpit.shifter_kind == ShifterControlKind::SequentialRallyStick) {
      append_tube_prop(m, sh_knob - V3{0.0f, 0.058f, 0.0f}, sh_knob + V3{0.0f, 0.058f, 0.0f},
                       0.017f, 0.017f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 14);
    } else {
      append_sphere_prop(m, sh_knob, 0.024f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    }
  }

  // 3. Pedal / Motorcycle Footpeg Bank (Exact Parallel-to-Sole `\` Pedal Tilt!)
  const float sp_ped = std::clamp(cockpit.pedal_spacing_m, 0.08f, 0.28f);
  const float py_base = p0[1] + cockpit.pedals_rel_pelvis_m[1] + floor_shift_y_m;
  const float pz_base = p0[2] + cockpit.pedals_rel_pelvis_m[2];

  if (cockpit.pedal_layout == PedalLayoutKind::MotorcyclePegs) {
    const V3 peg_l{p0[0] + sp_ped, py_base, pz_base};
    const V3 peg_r{p0[0] - sp_ped, py_base, pz_base};
    append_tube_prop(m, peg_l - V3{0.048f, 0.0f, 0.0f}, peg_l + V3{0.052f, 0.0f, 0.0f}, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    append_tube_prop(m, peg_r + V3{0.048f, 0.0f, 0.0f}, peg_r - V3{0.052f, 0.0f, 0.0f}, 0.010f, 0.010f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 10);
    const V3 toe_l = peg_l + V3{0.012f, 0.016f + 0.020f * inputs.shifting_blend_01, 0.095f};
    const V3 toe_r = peg_r + V3{-0.012f, 0.012f - 0.022f * inputs.brake_01, 0.095f};
    append_tube_prop(m, peg_l, toe_l, 0.0055f, 0.0055f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 8);
    append_tube_prop(m, peg_r, toe_r, 0.0055f, 0.0055f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue, 8);
  } else {
    const bool is_two = (cockpit.pedal_layout == PedalLayoutKind::TwoPedalAutomatic);
    const bool is_bus = (cockpit.pedal_layout == PedalLayoutKind::BusFloorHinged);
    auto add_pedal = [&](float px, float dep, float pad_w, float pad_h) {
      const float tilt_deg = (is_bus ? 40.0f : 36.0f) + 16.0f * dep;
      const float tilt_rad = tilt_deg * kDeg2Rad;
      const V3 pad_up{0.0f, std::cos(tilt_rad),  std::sin(tilt_rad)};   // Leans FORWARD at top (`\`) parallel to foot sole!
      const V3 pad_fw{0.0f, -std::sin(tilt_rad), std::cos(tilt_rad)};   // Points forward toward firewall (+Z)
      const V3 pad_c{p0[0] + cockpit.pedals_rel_pelvis_m[0] + px,
                     py_base - 0.014f * dep,
                     pz_base + 0.062f * dep};
      // Curved firewall-side arm attaches to back (+pad_fw) of pedal pad so it NEVER approaches toes!
      const V3 arm_back = pad_c + pad_fw * 0.010f;
      const V3 arm_bend = is_bus ? (pad_c + pad_fw * 0.025f - pad_up * (pad_h * 0.55f))
                                 : (pad_c + pad_fw * 0.055f + V3{0.0f, 0.09f, 0.0f});
      const V3 piv = is_bus ? V3{pad_c.x, py_base - 0.095f, pz_base - 0.015f}
                            : V3{pad_c.x, py_base + 0.25f,  pz_base + 0.135f};
      append_tube_prop(m, arm_back, arm_bend, 0.0065f, 0.0065f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 8);
      append_tube_prop(m, arm_bend, piv,      0.0065f, 0.0075f, anatomy::BoneMaterialKind::CobaltChromeAlloy, 8);
      append_box_prop(m, pad_c, {1.0f, 0.0f, 0.0f}, pad_up, pad_fw,
                      pad_w * 0.5f, pad_h * 0.5f, 0.007f, anatomy::BoneMaterialKind::AnodizedTitaniumBlue);
    };
    if (is_two) {
      add_pedal(+sp_ped * 0.65f, std::clamp(inputs.brake_01, 0.0f, 1.0f), 0.088f, 0.072f);
      add_pedal(-sp_ped * 1.10f, std::clamp(inputs.throttle_01, 0.0f, 1.0f), 0.050f, 0.125f);
    } else {
      add_pedal(+sp_ped * 1.15f, std::clamp(inputs.clutch_01, 0.0f, 1.0f), is_bus ? 0.072f : 0.058f, 0.074f);
      add_pedal(-sp_ped * 0.08f, std::clamp(inputs.brake_01, 0.0f, 1.0f),  is_bus ? 0.088f : 0.068f, 0.076f);
      add_pedal(-sp_ped * 1.10f, std::clamp(inputs.throttle_01, 0.0f, 1.0f), 0.050f, is_bus ? 0.155f : 0.125f);
    }
  }

  return m;
}

}  // namespace bs::physics
