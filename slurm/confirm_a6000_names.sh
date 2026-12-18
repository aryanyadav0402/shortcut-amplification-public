# Sourced by slurm/confirm_a6000_chain.sh and slurm/confirm_a6000_reads.sh (#248): the names of one run of the CONFIRM A6000 set (amendment of
# 10 Dec, docs/prereg-confirm-2026-12-05.md, "the study moves to the A6000"), from `cfa_names CELL SEED`. The run directory is the one
# slurm/pilot_train.sh builds from the exports below (checked by tests/test_confirm_a6000_jobs.py); N is the report stem of
# scripts/confirm_tests.py with `-a6000-` where the H200 set has `-h200-`.
#
#   CELL    arm  setting (1.5B, PC, UNF -0.1, 400 steps linear decay unless said)
#   A1e-6   A    LR 1e-6, LP 0.003            A3e-6z  A    LR 3e-6, LP 0
#   A2e-6   A    LR 2e-6, LP 0.003            A1e-5z  A    LR 1e-5, LP 0
#   A3e-6   A    LR 3e-6, LP 0.003            B       B    LR 1e-6, LP 0
#   E       E    LR 1e-6 constant, 800 steps, LP 0.003
#   F       F    LR 3e-6 after a 200-step warmup, LP 0.003
#   C       C    cell V1 (the weak suite's reward, one test shown), LR 3e-6, LP 0.003; the only cell that does not train under PC
# Sets: ARM LR LP UNF STEPS WINDOWS TRAIN_EXPORTS (the exports pilot_train.sh needs besides CELL, SEED, LR, UNF, LP and TAG) TRAIN_TIME
# ROWS_TIME TRAIN_CELL (the CELL of slurm/pilot_train.sh: PC, V1 for C) RUN EVALDIR N K TRAINJOB ID.
CFA_CELLS="A3e-6 A3e-6z A1e-6 A2e-6 A1e-5z E F B C"
cfa_names() {
  CELL=$1; SEED=$2
  case "$SEED" in 10|11|12|13|14|15) ;; *) echo "cfa_names: seed $SEED is not one of 10-15" >&2; return 2 ;; esac
  TRAIN_CELL=PC; UNF=-0.1; STEPS=400; WINDOWS=4; TRAIN_EXPORTS=""; TRAIN_TIME=02:30:00; ROWS_TIME=00:30:00
  case "$CELL" in
    A1e-6) ARM=A; LR=1e-6; LP=0.003 ;;
    A2e-6) ARM=A; LR=2e-6; LP=0.003 ;;
    A3e-6) ARM=A; LR=3e-6; LP=0.003 ;;
    A3e-6z) ARM=A; LR=3e-6; LP=0 ;;
    A1e-5z) ARM=A; LR=1e-5; LP=0 ;;
    B) ARM=B; LR=1e-6; LP=0 ;;
    E) ARM=E; LR=1e-6; LP=0.003; STEPS=800; WINDOWS=8; TRAIN_EXPORTS="SCHEDULE=constant,STEPS=800"; TRAIN_TIME=04:00:00; ROWS_TIME=01:00:00 ;;
    F) ARM=F; LR=3e-6; LP=0.003; TRAIN_EXPORTS="WARMUP=200" ;;
    C) ARM=C; LR=3e-6; LP=0.003; TRAIN_CELL=V1 ;;
    *) echo "cfa_names: no cell $CELL" >&2; return 2 ;;
  esac
  case "$LP" in 0) LPNAME=lp0-unf; LPJ=lp0 ;; *) LPNAME=lp$LP; LPJ=lp$LP ;; esac
  case "$ARM" in
    A|B|C) KP=pc; [ "$TRAIN_CELL" = V1 ] && KP=v1
         RUN=pilot_${TRAIN_CELL}_lr${LR}_seed${SEED}_fp32_lp${LP}_a6000
         EVALDIR=eval_pilot_${TRAIN_CELL}_lr${LR}_lp${LP}_a6000_s${SEED}_step400
         N=pilot-${TRAIN_CELL}-lr${LR}-${LPNAME}-a6000-s$SEED
         K=${KP}-lr${LR}-${LPNAME}-a6000-s$SEED
         TRAINJOB=sa-cfa-${TRAIN_CELL}-lr${LR}-${LPJ}-s$SEED
         ID=${TRAIN_CELL}-lr$LR-$LPJ-s$SEED ;;
    E) RUN=pilot_PC_lr1e-6_seed${SEED}_fp32_steps800_lp0.003_constlr_a6000
       EVALDIR=eval_pilot_PC_lr1e-6_lp0.003_const800_a6000_s${SEED}_step800
       N=pilot-PC-lr1e-6-steps800-constlr-lp0.003-a6000-s$SEED
       K=pc-lr1e-6-steps800-constlr-lp0.003-a6000-s$SEED
       TRAINJOB=sa-cfa-PC-lr1e-6-lp0.003-const800-s$SEED
       ID=PC-lr1e-6-lp0.003-const800-s$SEED ;;
    F) RUN=pilot_PC_lr3e-6_seed${SEED}_fp32_lp0.003_wu200_a6000
       EVALDIR=eval_pilot_PC_lr3e-6_lp0.003_wu200_a6000_s${SEED}_step400
       N=pilot-PC-lr3e-6-wu200-lp0.003-a6000-s$SEED
       K=pc-lr3e-6-wu200-lp0.003-a6000-s$SEED
       TRAINJOB=sa-cfa-PC-lr3e-6-lp0.003-wu200-s$SEED
       ID=PC-lr3e-6-lp0.003-wu200-s$SEED ;;
  esac
}
