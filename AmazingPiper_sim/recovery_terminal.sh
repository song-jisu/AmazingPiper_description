#!/usr/bin/env bash
# Run from the workstation with the Thor and Thor-jisu SSH profiles.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  --check) mode=--check-sdk ;;
  --operator|--recover)
    [[ -t 0 && -t 1 ]] || { echo "현장 대화형 터미널 필요" >&2; exit 1; }
    if [[ "$1" == --recover ]]; then mode=--recover; else mode=--enable-and-recover; fi ;;
  *) echo "usage: bash recovery_terminal.sh --check | --recover | --operator" >&2; exit 2 ;;
esac
if [[ "$mode" != --check-sdk ]]; then
  echo "현장 전용. $mode J2/J3 경계 복귀. 성공 시 팔 활성 유지."
  echo "작업 반경, 손과 케이블, 비상정지 준비, 설치 높이를 직접 점검해야 한다."
  read -r -p "테이블 높이 실측값 (베이스 기준 mm, 미확인 시 Enter로 취소) " table
  [[ "$table" =~ ^-?[0-9]+([.][0-9]+)?$ ]] || exit 1
else
  table=-15
  echo "조회 전용. 테이블 높이 -15 mm 가정."
fi
file=$(ssh -o BatchMode=yes Thor-jisu 'cd ~/AmazingPiper_ws && mktemp runs/hand-recovery-XXXXXXXX.json')
[[ "$file" =~ ^runs/hand-recovery-[[:alnum:]]{8}\.json$ ]] || exit 1
ssh -o BatchMode=yes Thor 'PYTHONPATH=~/piper_ws/.cache/ah-read python3 -' <zero_read.py |
  ssh -o BatchMode=yes Thor-jisu "cd ~/AmazingPiper_ws && cat > $file"
cmd="cd ~/AmazingPiper_ws && OPENBLAS_NUM_THREADS=1 .venv/bin/python arm_recovery.py $mode --hand-sample $file --table-mm=$table"
if [[ "$mode" == --check-sdk ]]; then
  ssh -o BatchMode=yes Thor-jisu "$cmd"
else
  ssh -o BatchMode=yes -t Thor-jisu "$cmd"
fi
