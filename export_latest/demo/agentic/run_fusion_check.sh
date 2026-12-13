#!/usr/bin/env bash
cd ~/work || exit 99
export ROOT=$HOME/work
source scripts/llvm_env.sh
bash scripts/build_llvm_plugin.sh > /tmp/fuse_plugin_build.log 2>&1
echo "PLUGIN_RC=$?"
grep -E "error:" /tmp/fuse_plugin_build.log | head -15
bash compiler/tests/run_tests.sh > /tmp/fuse_suite.log 2>&1
echo "SUITE_RC=$?"
grep -E "fuse|fusion" /tmp/fuse_suite.log
grep -c "^PASS" /tmp/fuse_suite.log
grep "^FAIL" /tmp/fuse_suite.log | head -10
tail -3 /tmp/fuse_suite.log
echo "--- debug log of positive (last skip reasons or fused line) ---"
grep -E "indirect-update-fuse" /tmp/fuse_suite.log | head -5
