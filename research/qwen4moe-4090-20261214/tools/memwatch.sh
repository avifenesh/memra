#!/bin/bash
# memwatch: sample host RSS of a pid + GPU memory every 2 s to CSV
pid=$1; out=$2; echo "t,rss_mib,gpu_mib,avail_mib" > $out; t0=$(date +%s)
while kill -0 $pid 2>/dev/null; do r=$(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status 2>/dev/null); g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); echo "$(( $(date +%s)-t0 )),$r,$g,$a" >> $out; sleep 2; done