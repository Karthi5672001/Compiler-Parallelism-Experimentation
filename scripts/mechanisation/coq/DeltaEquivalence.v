(* WP4: executor delta-application equivalence (statement-level).

Model: updates are (iteration, destination, delta) triples over
integer (unbounded) arithmetic. Sequential application folds the
list left-to-right. Two facts capture the executor's claim:

  * fold_perm_eq / grouped_fold_eq: the final state depends only
    on the multiset of updates, not their order -- so executing
    level-by-level (grouped by wavefront level) reaches the same
    final state as sequential execution. Corollary mod 2^64 for
    the fixed-width modular model.
  * batch_fold_simultaneous: within one level/batch whose
    destinations are distinct (NoDup), sequential fold equals
    simultaneous application -- the conflict-free parallel step.

Bounds/ownership are precondition-level (the runtime's bounds
+ distinctness evidence); the algebra here is unconditional.
No axioms: see CheckAssumptions.v (Print Assumptions).
*)

Require Import List ZArith Lia Bool Permutation.
Import ListNotations.
Open Scope Z_scope.

Definition upd_t := (nat * (nat * Z))%type.
Definition dest (u : upd_t) : nat := fst (snd u).
Definition delta (u : upd_t) : Z := snd (snd u).

Definition apply_upd (A : nat -> Z) (u : upd_t) : nat -> Z :=
  fun (d : nat) => if Nat.eq_dec d (dest u)
                   then (A d + delta u)%Z else A d.

Definition fold_seq (L : list upd_t) (A : nat -> Z) : nat -> Z :=
  fold_left apply_upd L A.

Fixpoint zsum (l : list Z) : Z :=
  match l with
  | [] => 0%Z
  | x :: xs => (x + zsum xs)%Z
  end.

Definition sum_deltas (L : list upd_t) (d : nat) : Z :=
  zsum (map delta (filter (fun u => Nat.eqb (dest u) d) L)).

Lemma fold_apply : forall L A d,
  fold_seq L A d = A d + sum_deltas L d.
Proof.
  induction L as [|a xs IH]; intros A d.
  - simpl. unfold fold_seq, sum_deltas. simpl. lia.
  - assert (Hfold : fold_seq (a :: xs) A d
                    = fold_seq xs (apply_upd A a) d) by reflexivity.
    rewrite Hfold, IH.
    unfold sum_deltas in *. simpl.
    destruct (Nat.eqb_spec (dest a) d) as [E|E].
    + destruct (Nat.eq_dec d (dest a)) as [_|C]; [|congruence].
      unfold apply_upd. destruct (Nat.eq_dec d (dest a)) as [_|C];
        [|congruence].
      simpl. lia.
    + unfold apply_upd. destruct (Nat.eq_dec d (dest a)) as [C|_];
        [congruence|].
      simpl. lia.
Qed.

Lemma list_sum_perm : forall l l' : list Z,
  Permutation l l' -> zsum l = zsum l'.
Proof.
  intros l l' H. induction H; simpl; lia.
Qed.

Lemma perm_filter : forall (p : upd_t -> bool) (l l' : list upd_t),
  Permutation l l' -> Permutation (filter p l) (filter p l').
Proof.
  intros p l l' H. induction H; simpl.
  - constructor.
  - destruct (p x); simpl.
    + constructor. exact IHPermutation.
    + exact IHPermutation.
  - destruct (p y); destruct (p x); simpl.
    + apply perm_swap.
    + apply Permutation_refl.
    + apply Permutation_refl.
    + apply Permutation_refl.
  - eapply Permutation_trans; eauto.
Qed.

Theorem fold_perm_eq : forall L L' A, Permutation L L' ->
  forall d, fold_seq L' A d = fold_seq L A d.
Proof.
  intros L L' A HP d.
  rewrite !fold_apply.
  f_equal.
  unfold sum_deltas.
  apply list_sum_perm.
  apply Permutation_map.
  apply perm_filter.
  apply Permutation_sym.
  exact HP.
Qed.

Lemma filter_all_upd : forall (p : upd_t -> bool) L,
  (forall u, In u L -> p u = true) -> filter p L = L.
Proof.
  intros p L. induction L as [|a xs IH]; intros H; simpl.
  - reflexivity.
  - rewrite (H a (or_introl eq_refl)).
    rewrite IH; auto. intros u Hu. apply H. right. exact Hu.
Qed.

Lemma perm_filter_append : forall (p : upd_t -> bool) L,
  Permutation (filter p L ++ filter (fun u => negb (p u)) L) L.
Proof.
  intros p L. induction L as [|a xs IH]; simpl.
  - constructor.
  - destruct (p a); simpl.
    + constructor. exact IH.
    + simpl.
      eapply Permutation_trans.
      * apply Permutation_sym. apply Permutation_middle.
      * constructor. exact IH.
Qed.

Fixpoint grouped (lvl : nat -> nat) (k : nat) (L : list upd_t)
  : list upd_t :=
  match k with
  | O => filter (fun u => Nat.eqb (lvl (fst u)) 0%nat) L
  | S k' => grouped lvl k'
              (filter (fun u => negb (Nat.eqb (lvl (fst u)) (S k'))) L)
            ++ filter (fun u => Nat.eqb (lvl (fst u)) (S k')) L
  end.

Lemma grouped_perm : forall k lvl L,
  (forall u, In u L -> (lvl (fst u) <= k)%nat) ->
  Permutation (grouped lvl k L) L.
Proof.
  induction k as [|k IH]; intros lvl L Hb.
  - assert (Hf : grouped lvl 0 L = L).
    { simpl. apply filter_all_upd. intros u Hu. apply Nat.eqb_eq.
      specialize (Hb u Hu). lia. }
    rewrite Hf. apply Permutation_refl.
  - simpl.
    eapply Permutation_trans.
    + apply Permutation_app_tail. apply IH.
      intros u Hu. apply filter_In in Hu. destruct Hu as [Hu Hb2].
      apply negb_true_iff in Hb2. apply Nat.eqb_neq in Hb2.
      specialize (Hb u Hu). lia.
    + rewrite Permutation_app_comm. apply perm_filter_append.
Qed.

Theorem grouped_fold_eq : forall k lvl L A,
  (forall u, In u L -> (lvl (fst u) <= k)%nat) ->
  forall d, fold_seq (grouped lvl k L) A d = fold_seq L A d.
Proof.
  intros k lvl L A Hb d.
  apply fold_perm_eq.
  apply Permutation_sym.
  apply grouped_perm. exact Hb.
Qed.

(* Simultaneous batch application: each destination gets its
 * (unique, by NoDup) delta from the batch, others are unchanged. *)
Definition simultaneous (A : nat -> Z) (batch : list upd_t) (d : nat) : Z :=
  match find (fun u => Nat.eqb (dest u) d) batch with
  | Some u => A d + delta u
  | None => A d
  end.

Lemma find_in_aux : forall (f : upd_t -> bool) l x,
  find f l = Some x -> In x l.
Proof.
  intros f l. induction l as [|a xs IH]; intros x H; simpl in H;
    [discriminate|].
  destruct (f a); inversion H; subst.
  - left. reflexivity.
  - right. auto.
Qed.

Lemma find_pred_aux : forall (f : upd_t -> bool) l x,
  find f l = Some x -> f x = true.
Proof.
  intros f l. induction l as [|a xs IH]; intros x H; simpl in H;
    [discriminate|].
  destruct (f a) eqn:E; inversion H; subst.
  - exact E.
  - auto.
Qed.

Lemma find_none_aux : forall (f : upd_t -> bool) l x,
  find f l = None -> In x l -> f x = false.
Proof.
  intros f l. induction l as [|a xs IH]; intros x H Hin; simpl in H;
    [contradiction|].
  destruct (f a) eqn:E.
  - discriminate.
  - destruct Hin as [->|Hin].
    + exact E.
    + auto.
Qed.

Lemma filter_none_upd : forall (p : upd_t -> bool) L,
  (forall u, In u L -> p u = false) -> filter p L = [].
Proof.
  intros p L. induction L as [|a xs IH]; intros H; simpl.
  - reflexivity.
  - rewrite (H a (or_introl eq_refl)).
    apply IH. intros u Hu. apply H. right. exact Hu.
Qed.

Lemma filter_single : forall L d u,
  NoDup (map dest L) -> In u L -> dest u = d ->
  filter (fun x => Nat.eqb (dest x) d) L = [u].
Proof.
  induction L as [|a xs IH]; intros d u Hnd Hin Hdest; simpl in *.
  - contradiction.
  - apply NoDup_cons_iff in Hnd. destruct Hnd as [Hnotin Hnd].
    destruct (Nat.eqb_spec (dest a) d) as [E|E].
    + assert (Hae : a = u).
      { destruct Hin as [H1|H1].
        - exact H1.
        - exfalso. apply Hnotin. rewrite E. rewrite <- Hdest.
          apply in_map. exact H1. }
      subst a. f_equal.
      apply filter_none_upd. intros x Hx.
      destruct (Nat.eqb_spec (dest x) d) as [Ex|Ex]; [|reflexivity].
      exfalso. apply Hnotin.
      assert (Hdx : dest x = dest u) by lia.
      rewrite <- Hdx. apply in_map. exact Hx.
    + destruct Hin as [H1|H1].
      * exfalso. apply E. rewrite H1. exact Hdest.
      * apply IH; auto.
Qed.

Theorem batch_fold_simultaneous : forall batch A,
  NoDup (map dest batch) ->
  forall d, fold_seq batch A d = simultaneous A batch d.
Proof.
  intros batch A Hnd d.
  rewrite fold_apply.
  unfold simultaneous, sum_deltas.
  destruct (find (fun u => Nat.eqb (dest u) d) batch) as [u|] eqn:E.
  - assert (Hdest : dest u = d).
    { pose proof (find_pred_aux _ _ _ E) as Hb.
      apply Nat.eqb_eq in Hb. exact Hb. }
    assert (Hin : In u batch) by (eapply find_in_aux; eauto).
    rewrite (filter_single batch d u Hnd Hin Hdest). simpl. lia.
  - assert (Hnone : filter (fun x => Nat.eqb (dest x) d) batch = []).
    { apply filter_none_upd. intros x Hx.
      exact (find_none_aux _ _ _ E Hx). }
    rewrite Hnone. simpl. lia.
Qed.

(* Modular corollary: equality over Z implies equality in Z/2^64. *)
Definition MOD64 : Z := 2^64.

Theorem fold_perm_mod64 : forall L L' A, Permutation L L' ->
  forall d, Z.modulo (fold_seq L' A d) MOD64 = Z.modulo (fold_seq L A d) MOD64.
Proof.
  intros L L' A HP d. rewrite (fold_perm_eq L L' A HP d). reflexivity.
Qed.
