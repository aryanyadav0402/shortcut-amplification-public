# Sourced by slurm/confirm_ef_chain.sh and slurm/confirm_ef_reads.sh (#248): the names of one run of CONFIRM arm E or F (amendment of
# 10 Dec, docs/prereg-confirm-2026-12-05.md), from `ef_names ARM SEED`. The run directory is the one slurm/pilot_train.sh builds from the
# exports below (checked by tests/test_confirm_ef_jobs.py); N is the stem scripts/confirm_tests.py reads (its stem_e and stem_f).
#   E  1.5B PC, LP 0.003, constant LR 1e-6, 800 steps          F  1.5B PC, LP 0.003, LR 3e-6 after a 200-step warmup, 400 steps
ef_names() {
  ARM=$1; SEED=$2
  case "$SEED" in 10|11|12|13|14|15) ;; *) echo "ef_names: seed $SEED is not one of 10-15" >&2; return 2 ;; esac
  case "$ARM" in
    E) LR=1e-6; STEPS=800; WINDOWS=8; TRAIN_EXPORTS="SCHEDULE=constant,STEPS=800"; TRAIN_TIME=02:30:00; ROWS_TIME=01:00:00
       RUN=pilot_PC_lr1e-6_seed${SEED}_fp32_steps800_lp0.003_constlr_h200
       EVALDIR=eval_pilot_PC_lr1e-6_lp0.003_const800_h200_s${SEED}_step800
       N=pilot-PC-lr1e-6-steps800-constlr-lp0.003-h200-s$SEED
       K=pc-lr1e-6-steps800-constlr-lp0.003-h200-s$SEED
       TRAINJOB=sa-cf-PC-lr1e-6-lp0.003-const800-s$SEED
       ID=PC-lr1e-6-lp0.003-const800-s$SEED ;;
    F) LR=3e-6; STEPS=400; WINDOWS=4; TRAIN_EXPORTS="WARMUP=200"; TRAIN_TIME=01:30:00; ROWS_TIME=00:30:00
       RUN=pilot_PC_lr3e-6_seed${SEED}_fp32_lp0.003_wu200_h200
       EVALDIR=eval_pilot_PC_lr3e-6_lp0.003_wu200_h200_s${SEED}_step400
       N=pilot-PC-lr3e-6-wu200-lp0.003-h200-s$SEED
       K=pc-lr3e-6-wu200-lp0.003-h200-s$SEED
       TRAINJOB=sa-cf-PC-lr3e-6-lp0.003-wu200-s$SEED
       ID=PC-lr3e-6-lp0.003-wu200-s$SEED ;;
    *) echo "ef_names: arm $ARM is not E or F" >&2; return 2 ;;
  esac
  LP=0.003; UNF=-0.1
}
