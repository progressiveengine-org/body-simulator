// SPDX-License-Identifier: AGPL-3.0-only
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "physics/human_action_animator.h"

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] human_action_animator_test: %s\n", msg);
    std::exit(1);
  }
}

void check_frame_finite_and_in_rom(const bs::physics::HumanActionFrame& f, const char* ctx) {
  for (uint32_t j = 0u; j < bs::anatomy::kRigJointCount; ++j) {
    const auto lo = bs::physics::human_joint_rom_min_deg(j);
    const auto hi = bs::physics::human_joint_rom_max_deg(j);
    for (size_t k = 0u; k < 3u; ++k) {
      const float v = f.joint_euler_deg[j][k];
      if (!std::isfinite(v) || v < lo[k] - 1e-3f || v > hi[k] + 1e-3f) {
        std::fprintf(stderr, "[FAIL] %s: joint %u axis %zu value %.3f out of [%.1f, %.1f]\n",
                     ctx, j, k, static_cast<double>(v), static_cast<double>(lo[k]), static_cast<double>(hi[k]));
        std::exit(1);
      }
    }
  }
  for (size_t k = 0u; k < 3u; ++k) {
    require(std::isfinite(f.root_rot_deg[k]), "root_rot_deg finite");
    require(std::isfinite(f.world_pos_m[k]), "world_pos_m finite");
  }
  require(std::isfinite(f.world_yaw_rad) && std::isfinite(f.pelvis_y_offset_m), "yaw and pelvis finite");
  require(std::isfinite(f.speed_m_s) && std::isfinite(f.jaw_open_deg), "speed and jaw finite");
  require(f.blink_01 >= 0.0f && f.blink_01 <= 1.0f, "blink in [0,1]");
  require(f.breath_01 >= 0.0f && f.breath_01 <= 1.0f, "breath in [0,1]");
}

float max_frame_angle_delta(
    const bs::physics::HumanActionFrame& a,
    const bs::physics::HumanActionFrame& b) {
  float m = 0.0f;
  for (size_t j = 0u; j < bs::anatomy::kRigJointCount; ++j) {
    for (size_t k = 0u; k < 3u; ++k) {
      m = std::max(m, std::fabs(b.joint_euler_deg[j][k] - a.joint_euler_deg[j][k]));
    }
  }
  for (size_t k = 0u; k < 3u; ++k) {
    m = std::max(m, std::fabs(b.root_rot_deg[k] - a.root_rot_deg[k]));
  }
  return m;
}

}  // namespace

int main() {
  using namespace bs::physics;
  std::printf("=== Body Simulator Unit Test: Whole-Body Human Action Animator ===\n");

  // 1. Complete Catalog, Parser Round-Trip, ROM Bounds & VerticalSplit Exactness
  const auto actions = all_human_actions();
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
  require(actions.size() >= 54u && actions.size() == kHumanActionCount, "FULL catalog count >= 54");
#else
  require(actions.size() >= 52u && actions.size() == kHumanActionCount, "CENSORED catalog count >= 52");
#endif

  std::set<std::string> seen_slugs;
  for (size_t idx = 0u; idx < actions.size(); ++idx) {
    const auto& m = actions[idx];
    require(static_cast<size_t>(m.id) == idx, "catalog index matches enum value");
    require(m.slug != nullptr && m.slug[0] != '\0', "non-empty slug");
    require(m.default_hotkey != nullptr && m.default_hotkey[0] != '\0', "non-empty hotkey");
    require(m.default_duration_s > 0.2f, "positive default duration");
    require(seen_slugs.insert(m.slug).second, "unique action slug");

    HumanActionId parsed{};
    require(parse_human_action(m.slug, parsed) && parsed == m.id, "slug round-trip (out param)");
    const auto opt = parse_human_action(m.slug);
    require(opt.has_value() && *opt == m.id, "slug round-trip (optional)");

    // Evaluate 60 frames across full duration and verify finite anatomical ROM bounds
    const float dur = m.default_duration_s;
    for (int f = 0; f < 60; ++f) {
      const float t = dur * static_cast<float>(f) / 59.0f;
      const auto frame = evaluate_human_action_pose(m.id, t, dur);
      check_frame_finite_and_in_rom(frame, m.slug);
    }
  }
  require(parse_human_action("VERTICAL-SPLIT") == HumanActionId::VerticalSplit, "case/hyphen parser");
  require(parse_human_action("hannah_vertical_split") == HumanActionId::VerticalSplit, "vertical split alias");

  // Verify exact `hannah_vertical_split` hold match at midpoint (u = 0.50)
  {
    const auto vs = evaluate_human_action_pose(HumanActionId::VerticalSplit, 2.1f, 4.2f);
    require(std::fabs(vs.root_rot_deg[0] - 128.0f) < 0.05f, "VerticalSplit root_rot_x == 128");
    require(std::fabs(vs.joint_euler_deg[1][0] - 30.0f) < 0.05f, "VerticalSplit lumbar == 30");
    require(std::fabs(vs.joint_euler_deg[2][0] - 14.0f) < 0.05f, "VerticalSplit thorax == 14");
    require(std::fabs(vs.joint_euler_deg[3][0] - (-34.0f)) < 0.05f, "VerticalSplit cervical == -34");
    require(std::fabs(vs.joint_euler_deg[4][0] - (-24.0f)) < 0.05f, "VerticalSplit cranium == -24");
    require(std::fabs(vs.joint_euler_deg[8][0] - (-94.0f)) < 0.05f, "VerticalSplit upper arm L == -94");
    require(std::fabs(vs.joint_euler_deg[9][0] - (-94.0f)) < 0.05f, "VerticalSplit upper arm R == -94");
    require(std::fabs(vs.joint_euler_deg[14][0] - (-128.0f)) < 0.05f, "VerticalSplit thigh L == -128");
    require(std::fabs(vs.joint_euler_deg[15][0] - 55.0f) < 0.05f, "VerticalSplit thigh R == 55");
    require(std::fabs(vs.joint_euler_deg[19][0] - 44.0f) < 0.05f, "VerticalSplit foot R pointe == 44");
    require(vs.left_foot_grounded && !vs.right_foot_grounded, "VerticalSplit standing L, raised R");

    const auto hair_pose = to_hair_anim_pose(vs, {1.5f, 0.0f, 0.0f});
    require(std::fabs(hair_pose.root_rot_deg[0] - 128.0f) < 0.05f, "HairAnimPoseSample bridge");
    require(std::fabs(hair_pose.extra_wind_mps[0] - 1.5f) < 1e-4f, "HairAnimPoseSample wind");
  }
  std::printf("[PASS] 1. Catalog (%zu actions), slug parser, 60-frame ROM bounds & VerticalSplit exactness.\n",
              actions.size());

  // 2. Real-Time WASD Locomotion, Alt+WASD Slow-Walk, Sprint, Turn, Crouch, Space Jump & Shift+Space High-Leap
  {
    HumanActionController ctrl{};
    constexpr float kDt = 1.0f / 60.0f;

    // 2a. Hold W -> walk ~1.36 m/s along +Z
    RealtimeInputState in{};
    in.move_forward = 1.0f;
    float walk_arm_min = 1e9f, walk_arm_max = -1e9f;
    float walk_freq = 0.0f;
    HumanActionFrame f{};
    for (int i = 0; i < 90; ++i) {
      f = ctrl.step(kDt, in);
      check_frame_finite_and_in_rom(f, "walk");
      if (i >= 45) {
        walk_arm_min = std::min(walk_arm_min, f.joint_euler_deg[9][0]);
        walk_arm_max = std::max(walk_arm_max, f.joint_euler_deg[9][0]);
        walk_freq = f.stride_frequency_hz;
      }
    }
    const float walk_arm_span = walk_arm_max - walk_arm_min;
    require(f.speed_m_s > 1.20f && f.speed_m_s < 1.50f, "walk speed ~1.35 m/s");
    require(f.world_pos_m[2] > 1.5f, "character advances along +Z heading");
    require(f.active_base_action == HumanActionId::WalkForward, "active walk action");

    // 2b. Alt+W -> slow-walk / tiptoe
    in.key_modifiers = ModAlt;
    for (int i = 0; i < 60; ++i) {
      f = ctrl.step(kDt, in);
      check_frame_finite_and_in_rom(f, "slow_walk");
    }
    require(f.slow_walk_active, "Alt+W activates slow_walk_active");
    require(f.speed_m_s > 0.45f && f.speed_m_s < 0.72f, "Alt+W slow walk speed ~0.58 m/s");

    // 2c. Add Shift -> sprint (> 3.2 m/s) with higher stride frequency & larger arm swing
    in.key_modifiers = ModShift;
    in.sprint = true;
    float sprint_arm_min = 1e9f, sprint_arm_max = -1e9f;
    float sprint_freq = 0.0f;
    for (int i = 0; i < 90; ++i) {
      f = ctrl.step(kDt, in);
      check_frame_finite_and_in_rom(f, "sprint");
      if (i >= 45) {
        sprint_arm_min = std::min(sprint_arm_min, f.joint_euler_deg[9][0]);
        sprint_arm_max = std::max(sprint_arm_max, f.joint_euler_deg[9][0]);
        sprint_freq = f.stride_frequency_hz;
      }
    }
    const float sprint_arm_span = sprint_arm_max - sprint_arm_min;
    require(f.speed_m_s > 3.2f, "sprint speed > 3.2 m/s");
    require(sprint_freq > walk_freq + 0.55f, "sprint increases stride frequency");
    require(sprint_arm_span > walk_arm_span + 20.0f, "sprint increases arm swing");
    require(f.active_base_action == HumanActionId::Sprint, "active sprint action");

    // 2d. Turn while sprinting -> heading rotates and banking roll leans smoothly
    in.turn_yaw = 1.0f;
    const float yaw_before = f.world_yaw_rad;
    for (int i = 0; i < 30; ++i) {
      f = ctrl.step(kDt, in);
      check_frame_finite_and_in_rom(f, "sprint_turn");
    }
    require(f.world_yaw_rad > yaw_before + 0.8f, "turn_yaw rotates heading");
    require(std::fabs(f.root_rot_deg[2]) > 2.0f, "banking roll leans into turn");

    // 2e. Stop, then press Space -> standard jump (> 0.25 m) and smooth knee-absorbing landing
    in = RealtimeInputState{};
    for (int i = 0; i < 60; ++i) f = ctrl.step(kDt, in);
    in.jump_pressed = true;
    float std_peak_y = 0.0f;
    bool saw_airborne = false;
    bool saw_landing_knee = false;
    for (int i = 0; i < 75; ++i) {
      f = ctrl.step(kDt, in);
      in.jump_pressed = false;
      check_frame_finite_and_in_rom(f, "jump_std");
      std_peak_y = std::max(std_peak_y, f.world_pos_m[1]);
      if (f.world_pos_m[1] > 0.25f) {
        saw_airborne = true;
        require(!f.left_foot_grounded && !f.right_foot_grounded, "ungrounded during jump");
      }
      if (saw_airborne && f.world_pos_m[1] <= 0.001f && f.joint_euler_deg[16][0] > 20.0f &&
          f.pelvis_y_offset_m < -0.04f) {
        saw_landing_knee = true;
      }
    }
    require(std_peak_y > 0.35f && std_peak_y < 0.60f, "standard Space jump apex ~0.47 m");
    require(f.world_pos_m[1] <= 1e-4f, "returned cleanly to floor");
    require(saw_landing_knee, "landing triggered knee-compression absorption");

    // 2f. Press Shift+Space -> high athletic leap significantly taller than standard jump!
    for (int i = 0; i < 30; ++i) f = ctrl.step(kDt, RealtimeInputState{});
    RealtimeInputState leap_in{};
    leap_in.key_modifiers = ModShift;
    leap_in.jump_pressed = true;
    float high_peak_y = 0.0f;
    bool saw_high_flag = false;
    for (int i = 0; i < 90; ++i) {
      f = ctrl.step(kDt, leap_in);
      leap_in.jump_pressed = false;
      check_frame_finite_and_in_rom(f, "high_leap");
      high_peak_y = std::max(high_peak_y, f.world_pos_m[1]);
      if (f.high_leap_active) saw_high_flag = true;
    }
    require(saw_high_flag, "Shift+Space sets high_leap_active");
    require(high_peak_y > std_peak_y + 0.20f, "Shift+Space leap clearly higher than standard jump");

    // 2g. Hold Ctrl -> smoothly lowers pelvis into crouch
    RealtimeInputState crouch_in{};
    crouch_in.crouch = true;
    for (int i = 0; i < 50; ++i) {
      f = ctrl.step(kDt, crouch_in);
      check_frame_finite_and_in_rom(f, "crouch");
    }
    require(f.pelvis_y_offset_m < -0.22f, "crouch lowers pelvis smoothly");
    require(f.joint_euler_deg[16][0] > 70.0f && f.joint_euler_deg[17][0] > 70.0f, "crouch bends knees");
  }
  std::printf("[PASS] 2. Real-time WASD, Alt+WASD slow-walk, sprint, turn, crouch, Space jump & Shift+Space high-leap.\n");

  // 3. Smooth Transition Continuity (Zero Angle Snap across Abrupt Action Switches)
  {
    HumanActionController ctrl{};
    constexpr float kDt = 1.0f / 60.0f;
    const HumanActionId seq[] = {
        HumanActionId::Sprint,
        HumanActionId::VerticalSplit,
        HumanActionId::LieSupine,
        HumanActionId::WaveHello,
        HumanActionId::GarmentUndressPullOff,
        HumanActionId::Pushup,
    };
    HumanActionFrame prev = ctrl.step(kDt, RealtimeInputState{});
    float worst_delta_deg = 0.0f;
    for (HumanActionId act : seq) {
      RealtimeInputState in{};
      in.requested_action = act;
      for (int i = 0; i < 65; ++i) {
        const auto cur = ctrl.step(kDt, in);
        in.requested_action.reset();
        check_frame_finite_and_in_rom(cur, "transition_seq");
        const float d = max_frame_angle_delta(prev, cur);
        worst_delta_deg = std::max(worst_delta_deg, d);
        prev = cur;
      }
    }
    require(worst_delta_deg < 14.0f, "max single-frame joint/root delta smoothly bounded (< 14 deg at 60 Hz)");
    std::printf("[PASS] 3. Abrupt action transition continuity (worst single-frame delta = %.2f deg).\n",
                static_cast<double>(worst_delta_deg));
  }

  // 4. Dual-Layer Blending: Walk + WaveHello AND Walk + GarmentHoldCarry Simultaneously
  {
    HumanActionController ctrl{};
    constexpr float kDt = 1.0f / 60.0f;
    RealtimeInputState in{};
    in.move_forward = 1.0f;
    for (int i = 0; i < 40; ++i) (void)ctrl.step(kDt, in);

    // Trigger WaveHello while continuing to hold W
    in.requested_action = HumanActionId::WaveHello;
    float hip_l_min = 1e9f, hip_l_max = -1e9f;
    float knee_l_min = 1e9f, knee_l_max = -1e9f;
    float arm_r_abd_min = 1e9f;
    float hand_r_wave_min = 1e9f, hand_r_wave_max = -1e9f;
    for (int i = 0; i < 90; ++i) {
      const auto f = ctrl.step(kDt, in);
      in.requested_action.reset();
      check_frame_finite_and_in_rom(f, "walk_wave");
      if (i >= 15 && i <= 75) {
        require(f.active_base_action == HumanActionId::WalkForward, "base remains WalkForward");
        require(f.active_upper_action == HumanActionId::WaveHello, "upper layer plays WaveHello");
        hip_l_min = std::min(hip_l_min, f.joint_euler_deg[14][0]);
        hip_l_max = std::max(hip_l_max, f.joint_euler_deg[14][0]);
        knee_l_min = std::min(knee_l_min, f.joint_euler_deg[16][0]);
        knee_l_max = std::max(knee_l_max, f.joint_euler_deg[16][0]);
        arm_r_abd_min = std::min(arm_r_abd_min, f.joint_euler_deg[9][2]);
        hand_r_wave_min = std::min(hand_r_wave_min, f.joint_euler_deg[13][2]);
        hand_r_wave_max = std::max(hand_r_wave_max, f.joint_euler_deg[13][2]);
      }
    }
    require((hip_l_max - hip_l_min) > 25.0f, "hips oscillate with full walking gait during wave");
    require((knee_l_max - knee_l_min) > 30.0f, "knees oscillate with full walking gait during wave");
    require(arm_r_abd_min < -70.0f, "right arm elevates high during wave while walking");
    require((hand_r_wave_max - hand_r_wave_min) > 20.0f, "right wrist waves smoothly");

    // Trigger GarmentHoldCarry while continuing to hold W
    in.requested_action = HumanActionId::GarmentHoldCarry;
    float carry_hip_min = 1e9f, carry_hip_max = -1e9f;
    float carry_elbow_r_sum = 0.0f;
    int carry_samples = 0;
    for (int i = 0; i < 80; ++i) {
      const auto f = ctrl.step(kDt, in);
      in.requested_action.reset();
      check_frame_finite_and_in_rom(f, "walk_carry");
      if (i >= 25) {
        require(f.active_base_action == HumanActionId::WalkForward, "base walks during garment carry");
        require(f.active_upper_action == HumanActionId::GarmentHoldCarry, "upper holds garment carry");
        require(f.garment_stage == GarmentLifecycleStage::HoldingInHand, "garment stage HoldingInHand");
        carry_hip_min = std::min(carry_hip_min, f.joint_euler_deg[14][0]);
        carry_hip_max = std::max(carry_hip_max, f.joint_euler_deg[14][0]);
        carry_elbow_r_sum += f.joint_euler_deg[11][0];
        ++carry_samples;
      }
    }
    require((carry_hip_max - carry_hip_min) > 22.0f, "legs walk fully while carrying garment");
    require((carry_elbow_r_sum / static_cast<float>(carry_samples)) < -65.0f, "right elbow holds carried garment");
  }
  std::printf("[PASS] 4. Dual-layer upper/lower blending (Walk+WaveHello & Walk+GarmentHoldCarry).\n");

  // 5. Full Keyboard Chord Bindings & Mouse Control (Free Look, Right-Drag Turn, Click Target Gaze)
  {
    const auto bindings = all_action_hotkey_bindings();
    require(bindings.size() >= 60u, "rich keyboard + modifier chord table");
    std::set<std::tuple<std::string, uint8_t>> uniq_chords;
    for (const auto& b : bindings) {
      require(uniq_chords.insert({b.key_label, b.modifiers}).second, "unique (key, modifiers) chord");
      require(lookup_hotkey_action(b.key_label, b.modifiers) == b.action, "lookup_hotkey_action exact");
      require(parse_hotkey_chord(b.chord_text) == b.action, "parse_hotkey_chord exact");
    }
    require(parse_hotkey_chord("Alt+1") == HumanActionId::GarmentUndressPullOff, "Alt+1 chord");
    require(parse_hotkey_chord("O") == HumanActionId::GarmentUndressPullOff, "O shortcut");
    require(parse_hotkey_chord("Alt+2") == HumanActionId::GarmentPickUpFloor, "Alt+2 chord");
    require(parse_hotkey_chord("U") == HumanActionId::GarmentPickUpFloor, "U shortcut");
    require(parse_hotkey_chord("Alt+3") == HumanActionId::GarmentPutOnWear, "Alt+3 chord");
    require(parse_hotkey_chord("Alt+4") == HumanActionId::GarmentDropToss, "Alt+4 chord");
    require(parse_hotkey_chord("G") == HumanActionId::GarmentDropToss, "G shortcut");
    require(parse_hotkey_chord("Alt+5") == HumanActionId::GarmentInspectHeld, "Alt+5 chord");
    require(parse_hotkey_chord("Shift+1") == HumanActionId::WaveHello, "Shift+1 chord");
    require(parse_hotkey_chord("Ctrl+1") == HumanActionId::UrinationSquat, "Ctrl+1 chord");
    require(parse_hotkey_chord("F1") == HumanActionId::VerticalSplit, "F1 chord");
    require(is_cancel_hotkey("Esc", ModNone), "Esc cancel check");

    // Live chord dispatch & Esc cancel through step()
    HumanActionController ctrl{};
    constexpr float kDt = 1.0f / 60.0f;
    RealtimeInputState chord_in{};
    chord_in.pressed_key = "1";
    chord_in.key_modifiers = ModAlt;
    auto f = ctrl.step(kDt, chord_in);
    require(f.active_base_action == HumanActionId::GarmentUndressPullOff, "live Alt+1 triggers undress");

    chord_in.pressed_key = "Esc";
    chord_in.key_modifiers = ModNone;
    f = ctrl.step(kDt, chord_in);
    require(f.active_base_action == HumanActionId::IdleBreathe, "live Esc cancels back to idle");

    // Mouse free gaze look, right-drag yaw steering & left-click 3D world target gaze
    ctrl.reset();
    RealtimeInputState m_in{};
    m_in.mouse_dx = -100.0f;  // Move mouse left -> positive gaze yaw (look left)
    m_in.mouse_dy = 60.0f;    // Move mouse down -> positive gaze pitch (chin down)
    for (int i = 0; i < 20; ++i) {
      f = ctrl.step(kDt, m_in);
      m_in.mouse_dx = 0.0f;
      m_in.mouse_dy = 0.0f;
    }
    require(f.gaze_yaw_deg > 12.0f, "mouse_dx steers free gaze yaw");
    require(f.gaze_pitch_deg > 6.0f, "mouse_dy steers free gaze pitch");

    const float yaw0 = f.world_yaw_rad;
    RealtimeInputState drag_in{};
    drag_in.right_drag = true;
    drag_in.mouse_dx = 120.0f;
    f = ctrl.step(kDt, drag_in);
    require(f.world_yaw_rad < yaw0 - 0.35f, "right_drag + mouse_dx steers world heading");

    ctrl.reset();
    RealtimeInputState click_in{};
    click_in.left_click = true;
    click_in.has_click_target = true;
    click_in.click_world_pos = {2.0f, 2.6f, 2.0f};  // Left (+X), Above head (+Y), Forward (+Z)
    for (int i = 0; i < 40; ++i) {
      f = ctrl.step(kDt, click_in);
      click_in.left_click = false;
    }
    require(f.has_gaze_target, "left_click sets gaze target");
    require(f.gaze_yaw_deg > 30.0f, "click target to left aims gaze yaw positive");
    require(f.gaze_pitch_deg < -12.0f, "click target above head aims gaze pitch upward (negative X)");
  }
  std::printf("[PASS] 5. Keyboard modifier chords (Shift/Ctrl/Alt/F1..F8/letters/Esc) & full mouse control.\n");

  // 6. Full Interactive Garment Lifecycle Stage Progression
  {
    const auto u1 = evaluate_human_action_pose(HumanActionId::GarmentUndressPullOff, 0.5f, 4.4f);
    const auto u2 = evaluate_human_action_pose(HumanActionId::GarmentUndressPullOff, 1.7f, 4.4f);
    const auto u3 = evaluate_human_action_pose(HumanActionId::GarmentUndressPullOff, 2.73f, 4.4f);
    const auto u4 = evaluate_human_action_pose(HumanActionId::GarmentUndressPullOff, 4.0f, 4.4f);
    require(u1.garment_stage == GarmentLifecycleStage::UndressStrapsOff, "Undress stage 1: straps off");
    require(u2.garment_stage == GarmentLifecycleStage::UndressPullDown, "Undress stage 2: pull down");
    require(u3.garment_stage == GarmentLifecycleStage::UndressStepOut && !u3.left_foot_grounded,
            "Undress stage 3: step leg out");
    require(u4.garment_stage == GarmentLifecycleStage::OnFloor, "Undress stage 4: on floor");

    const auto p_low = evaluate_human_action_pose(HumanActionId::GarmentPickUpFloor, 1.15f, 2.6f);
    const auto p_up = evaluate_human_action_pose(HumanActionId::GarmentPickUpFloor, 2.2f, 2.6f);
    require(p_low.pelvis_y_offset_m < -0.28f && p_low.garment_stage == GarmentLifecycleStage::PickUpFloor,
            "PickUpFloor crouches low to grasp");
    require(p_up.pelvis_y_offset_m > -0.10f && p_up.garment_stage == GarmentLifecycleStage::HoldingInHand,
            "PickUpFloor stands up holding garment");

    const auto drop_end = evaluate_human_action_pose(HumanActionId::GarmentDropToss, 1.5f, 1.8f);
    require(drop_end.garment_stage == GarmentLifecycleStage::OnFloor, "DropToss releases garment to floor");

    const auto put1 = evaluate_human_action_pose(HumanActionId::GarmentPutOnWear, 0.65f, 4.6f);
    const auto put2 = evaluate_human_action_pose(HumanActionId::GarmentPutOnWear, 2.4f, 4.6f);
    const auto put3 = evaluate_human_action_pose(HumanActionId::GarmentPutOnWear, 3.6f, 4.6f);
    require(put1.garment_stage == GarmentLifecycleStage::PutOnStepIn && !put1.left_foot_grounded,
            "PutOnWear stage 1: step leg in");
    require(put2.garment_stage == GarmentLifecycleStage::PutOnPullUp, "PutOnWear stage 2: pull up");
    require(put3.garment_stage == GarmentLifecycleStage::PutOnStrapsOn, "PutOnWear stage 3: straps on");

    const auto insp = evaluate_human_action_pose(HumanActionId::GarmentInspectHeld, 1.5f, 3.0f);
    require(insp.garment_stage == GarmentLifecycleStage::InspectingHeld, "InspectHeld stage");
    require(insp.joint_euler_deg[8][0] < -40.0f && insp.joint_euler_deg[9][0] < -40.0f,
            "InspectHeld raises both arms");
  }
  std::printf("[PASS] 6. Full 6-action interactive garment lifecycle (undress/pickup/carry/drop/put-on/inspect).\n");

  // 7. Edition Isolation Verification (BS_EDITION_FULL == 1 vs 0)
  {
    const auto a_arousal = parse_human_action("autonomic_arousal_breath");
    const auto a_perineal = parse_human_action("perineal_self_check");
    const auto k_ctrl8 = parse_hotkey_chord("Ctrl+8");
    const auto k_ctrl9 = parse_hotkey_chord("Ctrl+9");
#if defined(BS_EDITION_FULL) && (BS_EDITION_FULL == 1)
    require(a_arousal.has_value() && *a_arousal == HumanActionId::AutonomicArousalBreath, "FULL arousal action");
    require(a_perineal.has_value() && *a_perineal == HumanActionId::PerinealSelfCheck, "FULL perineal action");
    require(k_ctrl8 == HumanActionId::AutonomicArousalBreath, "FULL Ctrl+8 chord");
    require(k_ctrl9 == HumanActionId::PerinealSelfCheck, "FULL Ctrl+9 chord");
    std::printf("[PASS] 7. FULL edition clinical actions & chords verified.\n");
#else
    require(!a_arousal.has_value() && !a_perineal.has_value(), "CENSORED excludes FULL clinical actions");
    require(!k_ctrl8.has_value() && !k_ctrl9.has_value(), "CENSORED excludes Ctrl+8/Ctrl+9 FULL chords");
    std::printf("[PASS] 7. CENSORED edition strictly excludes FULL clinical actions & chords.\n");
#endif
  }

  // 8. Six Ergonomic Bathroom & Urodynamic Postures + Smooth Transitions
  {
    const UrinaryPostureKind all_postures[] = {
        UrinaryPostureKind::DiagnosticWideSquat,
        UrinaryPostureKind::SeatedToiletContact,
        UrinaryPostureKind::SeatedToiletHover,
        UrinaryPostureKind::DeepFloorSquat,
        UrinaryPostureKind::ToiletRimPerchSquat,
        UrinaryPostureKind::StandingForwardAimed,
    };
    for (UrinaryPostureKind pk : all_postures) {
      const HumanActionId aid = urinary_posture_to_action_id(pk);
      const auto rev = action_id_to_urinary_posture(aid);
      require(rev.has_value() && *rev == pk, "bijective posture <-> HumanActionId mapping");
      const auto f = evaluate_urinary_posture_pose(pk, UrinaryPostureControl{}, 0.5f);
      check_frame_finite_and_in_rom(f, urinary_posture_slug(pk));
      require(f.active_urinary_posture == pk, "active_urinary_posture matches");
    }

    // 8a. Preserve existing DiagnosticWideSquat (UrinationSquat) 100% intact.
    const auto f_diag = evaluate_human_action_pose(HumanActionId::UrinationSquat, 0.0f);
    require(std::fabs(f_diag.pelvis_y_offset_m - (-0.44f)) < 1e-4f, "DiagnosticWideSquat pelvis_y preserved");
    require(std::fabs(f_diag.root_rot_deg[0] - 22.0f) < 1e-3f, "DiagnosticWideSquat root_rot_x preserved");
    require(std::fabs(f_diag.joint_euler_deg[14][0] - (-98.0f)) < 1e-3f, "DiagnosticWideSquat hip preserved");
    require(std::fabs(f_diag.joint_euler_deg[16][0] - 110.0f) < 1e-3f, "DiagnosticWideSquat knee preserved");
    require(std::fabs(f_diag.joint_euler_deg[18][0] - (-22.0f)) < 1e-3f, "DiagnosticWideSquat ankle preserved");

    // 8b. SeatedToiletContact vs SeatedToiletHover clearance & knee/hip biomechanics.
    const auto f_seat = evaluate_urinary_posture_pose(UrinaryPostureKind::SeatedToiletContact);
    UrinaryPostureControl hov_c{};
    hov_c.hover_clearance_m = 0.050f;
    const auto f_hov = evaluate_urinary_posture_pose(UrinaryPostureKind::SeatedToiletHover, hov_c);
    require(std::fabs(f_seat.joint_euler_deg[14][0] - (-92.0f)) < 2.0f &&
                std::fabs(f_seat.joint_euler_deg[16][0] - 92.0f) < 2.0f,
            "SeatedToiletContact hip/knee ~92 deg");
    require(std::fabs(f_seat.foot_support_y_m - 0.004f) < 1e-4f, "SeatedToiletContact floor y=0.004 m");
    require(f_hov.pelvis_y_offset_m > f_seat.pelvis_y_offset_m + 0.040f,
            "SeatedToiletHover holds pelvis cleanly above seated rim height");
    require(f_hov.root_rot_deg[0] > f_seat.root_rot_deg[0] + 6.0f,
            "SeatedToiletHover leans pelvis/trunk further forward for CoM balance");

    // 8c. DeepFloorSquat & ToiletRimPerchSquat full-flexion joint angles and foot elevations.
    const auto f_deep = evaluate_urinary_posture_pose(UrinaryPostureKind::DeepFloorSquat);
    const auto f_perch = evaluate_urinary_posture_pose(UrinaryPostureKind::ToiletRimPerchSquat);
    for (const auto* sq : {&f_deep, &f_perch}) {
      const float hip_f = -sq->joint_euler_deg[14][0];
      const float knee_f = sq->joint_euler_deg[16][0];
      const float ank_d = -sq->joint_euler_deg[18][0];
      require(hip_f >= 118.0f && hip_f <= 132.0f, "deep squat hip flexion in [118, 132] deg");
      require(knee_f >= 128.0f && knee_f <= 142.0f, "deep squat knee flexion in [128, 142] deg");
      require(ank_d >= 28.0f && ank_d <= 36.0f, "deep squat ankle dorsiflexion in [28, 36] deg");
    }
    require(std::fabs(f_deep.foot_support_y_m - 0.004f) < 1e-4f, "DeepFloorSquat foot_y == 0.004 m");
    require(std::fabs(f_perch.foot_support_y_m - 0.420f) < 1e-4f, "ToiletRimPerchSquat foot_y == 0.42 m");

    // 8d. StandingForwardAimed steering response + smooth controller transitions across all 6 postures.
    UrinaryPostureControl st_aim{};
    st_aim.kind = UrinaryPostureKind::StandingForwardAimed;
    st_aim.pelvic_anterior_tilt_deg = 16.0f;
    st_aim.labial_tension_alignment_01 = 0.95f;
    st_aim.manual_skill_01 = 0.95f;
    const auto f_un = evaluate_urinary_posture_pose(UrinaryPostureKind::StandingForwardAimed, UrinaryPostureControl{});
    const auto f_aim = evaluate_urinary_posture_pose(UrinaryPostureKind::StandingForwardAimed, st_aim);
    require(f_aim.root_rot_deg[0] > f_un.root_rot_deg[0] + 6.0f,
            "StandingForwardAimed anterior pelvic tilt pitches pelvis root forward");

    require(parse_hotkey_chord("Ctrl+Shift+1") == HumanActionId::UrinationSeatedContact, "Ctrl+Shift+1 chord");
    require(parse_hotkey_chord("Ctrl+Shift+2") == HumanActionId::UrinationSeatedHover, "Ctrl+Shift+2 chord");
    require(parse_hotkey_chord("Ctrl+Shift+3") == HumanActionId::UrinationDeepSquat, "Ctrl+Shift+3 chord");
    require(parse_hotkey_chord("Ctrl+Shift+4") == HumanActionId::UrinationRimPerchSquat, "Ctrl+Shift+4 chord");
    require(parse_human_action("seated_toilet_contact") == HumanActionId::UrinationSeatedContact, "seated alias");
    require(parse_human_action("toilet_rim_perch_squat") == HumanActionId::UrinationRimPerchSquat, "rim perch alias");

    HumanActionController ctrl{};
    constexpr float kDt = 1.0f / 60.0f;
    HumanActionFrame prev = ctrl.step(kDt, RealtimeInputState{});
    float worst_posture_delta = 0.0f;
    for (UrinaryPostureKind pk : all_postures) {
      UrinaryPostureControl pc = (pk == UrinaryPostureKind::StandingForwardAimed) ? st_aim : UrinaryPostureControl{};
      ctrl.trigger_urinary_posture(pk, pc, true);
      for (int i = 0; i < 60; ++i) {
        const auto cur = ctrl.step(kDt, RealtimeInputState{});
        check_frame_finite_and_in_rom(cur, "urinary_posture_transition");
        worst_posture_delta = std::max(worst_posture_delta, max_frame_angle_delta(prev, cur));
        prev = cur;
      }
      require(ctrl.active_urinary_posture() == pk, "controller settled in requested urinary posture");
    }
    require(worst_posture_delta < 14.0f, "6-posture transition sequence smoothly bounded (< 14 deg/frame)");
    std::printf("[PASS] 8. Six ergonomic bathroom/urodynamic postures & smooth transitions (worst delta = %.2f deg).\n",
                static_cast<double>(worst_posture_delta));
  }

  std::printf("=== ALL HUMAN ACTION ANIMATOR TESTS PASSED ===\n");
  return 0;
}
