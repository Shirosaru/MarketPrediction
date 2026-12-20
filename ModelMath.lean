import Mathlib

namespace ModelMath

def dailyReturn (ending starting : ℚ) : ℚ := ending / starting - 1

def relativeOutcome (assetEnd assetStart benchmarkEnd benchmarkStart : ℚ) : ℚ :=
  if dailyReturn assetEnd assetStart > dailyReturn benchmarkEnd benchmarkStart then 1 else 0

theorem positive_price_return_gt_neg_one {ending starting : ℚ}
    (hEnding : 0 < ending) (hStarting : 0 < starting) :
    -1 < dailyReturn ending starting := by
  unfold dailyReturn
  have hReturn : 0 < ending / starting := div_pos hEnding hStarting
  linarith

theorem relative_return_iff_cross_product
    {assetEnd assetStart benchmarkEnd benchmarkStart : ℚ}
    (hAssetStart : 0 < assetStart) (hBenchmarkStart : 0 < benchmarkStart) :
    dailyReturn assetEnd assetStart > dailyReturn benchmarkEnd benchmarkStart ↔
      assetEnd * benchmarkStart > benchmarkEnd * assetStart := by
  unfold dailyReturn
  constructor
  · intro h
    have hReturns : benchmarkEnd / benchmarkStart < assetEnd / assetStart := by linarith
    exact (div_lt_div_iff₀ hBenchmarkStart hAssetStart).mp hReturns
  · intro h
    have hCross : benchmarkEnd * assetStart < assetEnd * benchmarkStart := h
    have hReturns := (div_lt_div_iff₀ hBenchmarkStart hAssetStart).mpr hCross
    linarith

theorem relative_outcome_is_binary
    (assetEnd assetStart benchmarkEnd benchmarkStart : ℚ) :
    relativeOutcome assetEnd assetStart benchmarkEnd benchmarkStart = 0 ∨
      relativeOutcome assetEnd assetStart benchmarkEnd benchmarkStart = 1 := by
  unfold relativeOutcome
  split <;> simp

def brierTerm (probability outcome : ℚ) : ℚ := (probability - outcome) ^ 2

theorem brier_term_nonnegative (probability outcome : ℚ) :
    0 ≤ brierTerm probability outcome := by
  unfold brierTerm
  positivity

theorem brier_term_at_most_one
    {probability outcome : ℚ}
    (hProbabilityLow : 0 ≤ probability) (hProbabilityHigh : probability ≤ 1)
    (hOutcomeBinary : outcome = 0 ∨ outcome = 1) :
    brierTerm probability outcome ≤ 1 := by
  rcases hOutcomeBinary with hZero | hOne
  · rw [hZero]
    unfold brierTerm
    nlinarith
  · rw [hOne]
    unfold brierTerm
    nlinarith

def shrinkProbability (probability weight : ℚ) : ℚ :=
  1 / 2 + weight * (probability - 1 / 2)

theorem shrink_probability_stays_bounded
    {probability weight : ℚ}
    (hProbabilityLow : 0 ≤ probability) (hProbabilityHigh : probability ≤ 1)
    (hWeightLow : 0 ≤ weight) (hWeightHigh : weight ≤ 1) :
    0 ≤ shrinkProbability probability weight ∧ shrinkProbability probability weight ≤ 1 := by
  constructor
  · unfold shrinkProbability
    have hProduct : 0 ≤ weight * probability := mul_nonneg hWeightLow hProbabilityLow
    have hRemainder : 0 ≤ (1 - weight) * (1 / 2 : ℚ) :=
      mul_nonneg (by linarith) (by norm_num)
    nlinarith
  · unfold shrinkProbability
    have hProduct : weight * probability ≤ weight := by
      calc
        weight * probability ≤ weight * 1 := mul_le_mul_of_nonneg_left hProbabilityHigh hWeightLow
        _ = weight := by ring
    have hRemainder : (1 - weight) * (1 / 2 : ℚ) ≤ 1 - weight := by
      nlinarith [mul_nonneg (by linarith : 0 ≤ 1 - weight) (by norm_num : 0 ≤ (1 / 2 : ℚ))]
    nlinarith

theorem fictional_stress_example :
    (3 / 5 : ℚ) * (-1 / 5) + (2 / 5 : ℚ) * 0 = -3 / 25 := by
  norm_num

end ModelMath