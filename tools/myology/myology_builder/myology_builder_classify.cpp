// SPDX-License-Identifier: AGPL-3.0-only
/**
 * Clinical muscle/tendon/aponeurosis classification: region routing, TPS
 * chain selection, and anatomical triangle budgets (`bs_myology_builder`).
 */

#include "myology_builder_common.h"

namespace bs::myology_builder_detail {

void classify_muscle(const std::string& name_lower, int8_t side, uint8_t& out_region, int& out_tps,
                     size_t& out_target_tris, bool& out_is_aponeurosis, bool& out_is_tendon) {
  out_is_aponeurosis = contains(name_lower, "iliotibial") || contains(name_lower, "linea alba") ||
                       contains(name_lower, "retinaculum") || contains(name_lower, "fascia") ||
                       contains(name_lower, "aponeuro") || contains(name_lower, "decussation") ||
                       contains(name_lower, "tendinous arch");
  out_is_tendon = contains(name_lower, "calcaneal tendon") || contains(name_lower, "intermediate tendon");

  const bool is_pelvic_floor =
      contains(name_lower, "coccygeus") || contains(name_lower, "iliococcygeus") ||
      contains(name_lower, "pubococcygeus") || contains(name_lower, "puborectalis") ||
      contains(name_lower, "levator ani") || contains(name_lower, "perineal");

  // 1. Region & TPS routing
  const bool is_head_neck =
      contains(name_lower, "platysma") || contains(name_lower, "sternocleidomastoid") ||
      contains(name_lower, "scalenus") || contains(name_lower, "digastric") ||
      contains(name_lower, "mylohyoid") || contains(name_lower, "geniohyoid") ||
      contains(name_lower, "stylohyoid") || contains(name_lower, "omohyoid") ||
      contains(name_lower, "sternohyoid") || contains(name_lower, "sternothyroid") ||
      contains(name_lower, "thyrohyoid") || contains(name_lower, "longus colli") ||
      contains(name_lower, "longus capitis") || contains(name_lower, "rectus capitis") ||
      contains(name_lower, "obliquus capitis") || contains(name_lower, "splenius") ||
      contains(name_lower, "cervicis") || contains(name_lower, "capitis") ||
      contains(name_lower, "cervical") || contains(name_lower, "intermediate tendon");

  const bool is_upper_limb =
      contains(name_lower, "deltoid") || contains(name_lower, "biceps brachii") ||
      contains(name_lower, "triceps brachii") || contains(name_lower, "brachialis") ||
      contains(name_lower, "coracobrachialis") || contains(name_lower, "brachioradialis") ||
      contains(name_lower, "anconeus") || contains(name_lower, "pronator") ||
      contains(name_lower, "supinator") || contains(name_lower, "carpi") ||
      contains(name_lower, "palmaris") || contains(name_lower, "pollicis") ||
      contains(name_lower, "indicis") || contains(name_lower, "of left hand") ||
      contains(name_lower, "of right hand") || contains(name_lower, "of hand") ||
      contains(name_lower, "wrist") || contains(name_lower, "digitorum superficialis") ||
      contains(name_lower, "digitorum profundus") || (contains(name_lower, "extensor digitorum") && !contains(name_lower, "longus")) ||
      contains(name_lower, "extensor digiti minimi") || contains(name_lower, "supraspinatus") ||
      contains(name_lower, "infraspinatus") || contains(name_lower, "subscapularis") ||
      contains(name_lower, "teres major") || contains(name_lower, "teres minor") ||
      contains(name_lower, "subclavius") || contains(name_lower, "pectoralis minor");

  const bool is_trunk_shoulder_bridge =
      contains(name_lower, "pectoralis major") || contains(name_lower, "serratus anterior") ||
      contains(name_lower, "trapezius") || contains(name_lower, "rhomboid") ||
      contains(name_lower, "levator scapulae");

  const bool is_lower_leg =
      contains(name_lower, "gastrocnemius") || contains(name_lower, "soleus") ||
      contains(name_lower, "calcaneal tendon") || contains(name_lower, "plantaris") ||
      contains(name_lower, "popliteus") || contains(name_lower, "tibialis") ||
      contains(name_lower, "fibularis") || contains(name_lower, "hallucis") ||
      contains(name_lower, "of left foot") || contains(name_lower, "of right foot") ||
      contains(name_lower, "of foot") || contains(name_lower, "digitorum longus") ||
      contains(name_lower, "digitorum brevis") || contains(name_lower, "flexor accessorius");

  const bool is_hip_thigh =
      contains(name_lower, "gluteus") || contains(name_lower, "tensor fasciae") ||
      contains(name_lower, "iliotibial") || contains(name_lower, "piriformis") ||
      contains(name_lower, "obturator") || contains(name_lower, "gemellus") ||
      contains(name_lower, "quadratus femoris") || contains(name_lower, "iliacus") ||
      contains(name_lower, "psoas") || contains(name_lower, "pectineus") ||
      contains(name_lower, "sartorius") || contains(name_lower, "rectus femoris") ||
      contains(name_lower, "vastus") || (contains(name_lower, "adductor ") && !contains(name_lower, "pollicis") && !contains(name_lower, "hallucis")) ||
      contains(name_lower, "gracilis") || contains(name_lower, "biceps femoris") ||
      contains(name_lower, "semitendinosus") || contains(name_lower, "semimembranosus");

  if (is_pelvic_floor) {
    // Route clinical MRI pelvic floor to HipThigh mesh (`region=3`), warped via bilateral TrunkCore TPS (`tps=1`,
    // anchored symmetrically onto Pelvis_L + Pelvis_R + Sacrum for authentic Female/Male obstetric outlet dimorphism!)
    out_region = 3u;
    out_tps = 1;
  } else if (is_lower_leg) {
    out_region = 4u;
    out_tps = (side >= 0) ? 4 : 5;
  } else if (is_hip_thigh) {
    out_region = 3u;
    out_tps = (side >= 0) ? 4 : 5;
  } else if (is_upper_limb) {
    out_region = 2u;
    out_tps = (side >= 0) ? 2 : 3;
  } else if (is_trunk_shoulder_bridge) {
    out_region = 1u;
    out_tps = (side >= 0) ? 2 : 3;  // Uses UpperLimb TPS which includes Sternum+Spine+Ribs+Scapula+Humerus!
  } else if (is_head_neck) {
    out_region = 0u;
    out_tps = 0;
  } else {
    out_region = 1u;
    out_tps = 1;
  }

  // 2. Anatomical triangle budget (elevated on bending hero joints to prevent squat/shoulder triangular kinks!)
  const bool is_hero_hi =
      contains(name_lower, "pectoralis major") || contains(name_lower, "deltoid") ||
      contains(name_lower, "trapezius") || contains(name_lower, "gluteus maximus") ||
      contains(name_lower, "vastus lateralis") || contains(name_lower, "iliotibial") ||
      contains(name_lower, "external oblique") || contains(name_lower, "serratus anterior") ||
      contains(name_lower, "adductor magnus") || contains(name_lower, "gracilis");

  const bool is_hero =
      is_hero_hi ||
      contains(name_lower, "gluteus medius") || contains(name_lower, "rectus femoris") ||
      contains(name_lower, "vastus medialis") || contains(name_lower, "vastus intermedius") ||
      contains(name_lower, "biceps brachii") || contains(name_lower, "triceps brachii") ||
      contains(name_lower, "gastrocnemius") || contains(name_lower, "soleus") ||
      contains(name_lower, "sternocleidomastoid") || contains(name_lower, "platysma") ||
      contains(name_lower, "infraspinatus") || contains(name_lower, "biceps femoris") ||
      contains(name_lower, "semitendinosus") || contains(name_lower, "semimembranosus") ||
      contains(name_lower, "sartorius") || contains(name_lower, "tibialis anterior") ||
      contains(name_lower, "brachioradialis") || contains(name_lower, "calcaneal tendon") ||
      contains(name_lower, "tensor fasciae") || contains(name_lower, "brachialis") ||
      contains(name_lower, "teres major");

  const bool is_mid_hi =
      contains(name_lower, "adductor longus") || contains(name_lower, "adductor brevis") ||
      contains(name_lower, "adductor minimus") || contains(name_lower, "obturator") ||
      contains(name_lower, "pectineus") || contains(name_lower, "iliacus") ||
      contains(name_lower, "psoas") || contains(name_lower, "piriformis") ||
      contains(name_lower, "extensor digitorum") || contains(name_lower, "flexor digitorum") ||
      contains(name_lower, "extensor pollicis longus") || contains(name_lower, "flexor pollicis longus");

  const bool is_hand_intrinsic =
      contains(name_lower, "of left hand") || contains(name_lower, "of right hand") ||
      contains(name_lower, "pollicis brevis") || contains(name_lower, "opponens") ||
      contains(name_lower, "adductor pollicis");

  const bool is_small =
      contains(name_lower, "rotator") || contains(name_lower, "intertransversar") ||
      contains(name_lower, "interspinal") || contains(name_lower, "levatores costarum") ||
      contains(name_lower, "of left foot") || contains(name_lower, "of right foot") ||
      contains(name_lower, "hallucis brevis") || contains(name_lower, "digitorum brevis") ||
      contains(name_lower, "suboccipital") || contains(name_lower, "obliquus capitis") ||
      contains(name_lower, "rectus capitis");

  if (contains(name_lower, "gluteus maximus")) out_target_tris = 4800u;
  else if (contains(name_lower, "pectoralis major")) out_target_tris = 2400u;
  else if (is_hero_hi) out_target_tris = 1480u;
  else if (is_hero) out_target_tris = 1120u;
  else if (is_mid_hi) out_target_tris = 820u;
  else if (is_hand_intrinsic) out_target_tris = (contains(name_lower, "set of")) ? 520u : 320u;
  else if (is_pelvic_floor) out_target_tris = (contains(name_lower, "perineal") || contains(name_lower, "tendinous arch")) ? 320u : 460u;
  else if (is_small) out_target_tris = 160u;
  else out_target_tris = 380u;
}

}  // namespace bs::myology_builder_detail
