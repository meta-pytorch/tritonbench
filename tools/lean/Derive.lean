namespace KernelMath.Attention
open Lean.Grind
noncomputable section
set_option maxHeartbeats 1000000

declare_syntax_cat choices
syntax term : choices
syntax term "," choices : choices
syntax "deriveWitness " "[" choices "]" " with " tactic : tactic
macro_rules
  | `(tactic| deriveWitness [$x:term] with $k:tactic) => `(tactic| (refine ⟨$x, ?_⟩; $k; done))
  | `(tactic| deriveWitness [$x:term, $xs:choices] with $k:tactic) =>
    `(tactic| first | (refine ⟨$x, ?_⟩; $k; done) | deriveWitness [$xs:choices] with $k)

variable {α ι κ : Type}

def reduceSum [CommRing α] (f : ι → α) : List ι → α
  | [] => 0
  | i :: xs => f i + reduceSum f xs

theorem sum_append [CommRing α] (f : ι → α) (xs ys : List ι) :
    reduceSum f (xs ++ ys) = reduceSum f xs + reduceSum f ys := by
  induction xs with
  | nil => simp [reduceSum]; grind
  | cons x xs ih => simp only [List.cons_append, reduceSum, ih]; grind

theorem projected_dot [CommRing α] (xs : List ι) (x g : ι → α) (r : α) :
    reduceSum (fun i => (x i*r)*g i) xs = r * reduceSum (fun i => x i*g i) xs := by
  induction xs with
  | nil => simp [reduceSum]; grind
  | cons i xs ih => simp only [reduceSum, ih]; grind

def rmsProjectionDegree : { k : Nat // ∀ {α : Type} [Field α] (r g x total n : α),
    r*g - x*(r^3/n)*total = r*(g - (x*r)*(r^k*total/n)) } := by
  deriveWitness [0, 1, 2, 3] with (intro α inst r g x total n; grind)

theorem rms_row_gradient [Field α] (xs : List ι) (x g : ι → α) (i : ι) (r n : α) :
    r*g i - x i*(r^3/n)*reduceSum (fun j => x j*g j) xs =
    r*(g i - (x i*r)*(reduceSum (fun j => (x j*r)*g j) xs/n)) := by
  rw [projected_dot]
  grind

def liveMeanDegree : { k : Nat // ∀ {α : Type} [Field α] (s live capacity width : α),
    live ≠ 0 → capacity ≠ 0 → width ≠ 0 →
    (s/(capacity*width))*(capacity/live)^k = s/(live*width) } := by
  deriveWitness [0, 1, 2] with (intro α inst s live capacity width hl hc hw; grind)

def copies [CommRing α] : Nat → α → α
  | 0, _ => 0
  | k+1, x => copies k x + x

def varianceCrossTerms : { c : Nat // ∀ {α : Type} [CommRing α] (x m μ : α),
    (x-μ)^2 = (x-m)^2 + (m-μ)^2 + copies c ((x-m)*(m-μ)) } := by
  deriveWitness [0, 1, 2, 3] with (intro α inst x m μ; simp only [copies] <;> grind)

theorem centered_variance [CommRing α] (xs : List ι) (x : ι → α) (m μ : α)
    (centered : reduceSum (fun i => x i-m) xs = 0) :
    reduceSum (fun i => (x i-μ)^2) xs = reduceSum (fun i => (x i-m)^2) xs + copies xs.length ((m-μ)^2) := by
  have expand (ys : List ι) : reduceSum (fun i => (x i-μ)^2) ys = reduceSum (fun i => (x i-m)^2) ys +
      copies ys.length ((m-μ)^2) + 2*(m-μ)*reduceSum (fun i => x i-m) ys := by
    induction ys with
    | nil => simp [reduceSum, copies]; grind
    | cons i ys ih => simp only [List.length_cons, reduceSum, copies, ih]; grind
  rw [expand, centered]; grind

theorem one_row_tile {n width : Nat} (hn : 0 < n) (fits : n ≤ width) : (n+width-1)/width = 1 := by
  have hw := Nat.lt_of_lt_of_le hn fits
  have lo : 1 ≤ (n+width-1)/width := (Nat.le_div_iff_mul_le hw).2 (by omega)
  have hi : (n+width-1)/width < 2 := (Nat.div_lt_iff_lt_mul hw).2 (by omega)
  omega

theorem reduce_partials [CommRing α] (chunks : List (List ι)) (f : ι → α) :
    reduceSum f chunks.flatten = reduceSum (reduceSum f) chunks := by
  induction chunks with
  | nil => rfl
  | cons chunk chunks ih => simp only [List.flatten_cons, sum_append, reduceSum, ih]

theorem omit_padded_values [CommRing α] (activate : α → α) (live : List (α × α)) (padding : List α) :
    reduceSum (fun t => activate t.1*t.2) (live ++ padding.map fun s => (s, (0:α))) =
    reduceSum (fun t => activate t.1*t.2) live := by
  have zero : reduceSum (fun t : α × α => activate t.1*t.2) (padding.map fun s => (s, (0:α))) = 0 := by
    induction padding with
    | nil => rfl
    | cons s ss ih => simp only [List.map_cons, reduceSum, ih]; grind
  rw [sum_append, zero]; grind

theorem live_query_prefix {β : Type} (rowOutput : ι → β) (live extra : List ι) :
    ((live ++ extra).map rowOutput).take live.length = live.map rowOutput := by
  induction live with
  | nil => rfl
  | cons i live ih => exact congrArg (List.cons (rowOutput i)) ih

theorem zero_padding_mass [CommRing α] (live : List α) (pad : Nat) :
    reduceSum id (live ++ List.replicate pad 0) = reduceSum id live := by
  have h : reduceSum id (List.replicate pad (0:α)) = 0 := by
    induction pad with
    | zero => rfl
    | succ n ih => simp only [List.replicate_succ, reduceSum, ih, id_eq]; grind
  rw [sum_append,h]; grind

theorem fuse_row_preprocessing {a b : Type} (rows : List ι) (scaledKeys : ι → a) (delta : ι → b) :
    let both := rows.map fun i => (scaledKeys i, delta i)
    both.map Prod.fst = rows.map scaledKeys ∧ both.map Prod.snd = rows.map delta := by
  simp [List.map_map, Function.comp_def]

theorem delta_from_output [CommRing α] (keys : List κ) (dims : List ι)
    (p : κ → α) (v : κ → ι → α) (g : ι → α) :
    reduceSum (fun k => p k * reduceSum (fun d => v k d*g d) dims) keys =
    reduceSum (fun d => reduceSum (fun k => p k*v k d) keys * g d) dims := by
  induction keys with
  | nil =>
    simp only [reduceSum]
    induction dims with
    | nil => rfl
    | cons d ds ih => simp only [reduceSum]; grind
  | cons k keys ih =>
    simp only [reduceSum]
    rw [ih]
    clear ih
    induction dims with
    | nil => simp only [reduceSum]; grind
    | cons d ds ih => simp only [reduceSum]; grind

theorem split_key_adjoints [CommRing α] {β : Type} (left right : List κ) (qs : List ι) (i : ι)
    (p dp : ι → κ → α) (delta q dy : ι → α) (k : κ → α) (scale : α) (emit : α → α → β) :
    let ds := fun i j => p i j * (dp i j - delta i)
    let gradKV := fun j => emit (scale * reduceSum (fun i => ds i j*q i) qs) (reduceSum (fun i => p i j*dy i) qs)
    let dq := fun j => scale * ds i j * k j
    (left ++ right).map gradKV = left.map gradKV ++ right.map gradKV ∧
    reduceSum dq (left ++ right) = reduceSum dq left + reduceSum dq right := by
  simp [List.map_append, sum_append]

theorem head_lse_bounds (h n i : Nat) :
    (h*n ≤ h*n+i ∧ h*n+i < (h+1)*n) ↔ i < n := by
  rw [Nat.succ_mul]
  omega

theorem causal_partition (tile rows width lane key : Nat) (hw : 0 < width) (hl : lane < rows) :
    let c := tile*rows
    let p := (c/width)*width
    p ≤ c ∧ c < p+width ∧
    ((key < p ∨ (p ≤ key ∧ key < (tile+1)*rows ∧ key ≤ c+lane)) ↔ key ≤ c+lane) ∧ ¬(key < p ∧ p ≤ key) := by
  dsimp only
  rw [Nat.succ_mul]
  have h : (tile*rows/width)*width + tile*rows%width = tile*rows := by simpa [Nat.mul_comm] using Nat.div_add_mod (tile*rows) width
  have hr := Nat.mod_lt (tile*rows) hw
  omega

structure SearchResults where
  normalizedDotScalePower : Nat
  liveMeanCorrectionPower : Nat
  centeredVarianceCrossCoefficient : Nat

#reduce ({ normalizedDotScalePower := rmsProjectionDegree.1, liveMeanCorrectionPower := liveMeanDegree.1, centeredVarianceCrossCoefficient := varianceCrossTerms.1 } : SearchResults)
end
end KernelMath.Attention
