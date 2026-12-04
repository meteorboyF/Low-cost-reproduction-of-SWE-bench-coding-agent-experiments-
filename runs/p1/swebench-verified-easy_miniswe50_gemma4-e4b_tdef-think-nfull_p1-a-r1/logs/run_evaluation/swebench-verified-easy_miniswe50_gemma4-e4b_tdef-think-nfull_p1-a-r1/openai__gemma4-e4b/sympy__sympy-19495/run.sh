#!/bin/bash
cd /testbed || { echo "no /testbed"; exit 90; }
git config --global --add safe.directory /testbed 2>/dev/null || true
applied=0
for cmd in "git apply --verbose" "git apply --verbose --reject" "patch --batch --fuzz=5 -p1 -i"; do
  if $cmd /swepipe_io/patch.diff; then echo ">>>>> Applied Patch"; applied=1; break; fi
  echo "apply attempt failed: $cmd"
done
if [ "$applied" -ne 1 ]; then echo ">>>>> Patch Apply Failed"; exit 99; fi
bash /swepipe_io/eval.sh > /swepipe_io/test_output.txt 2>&1
echo "EVAL_EXIT=$?"
