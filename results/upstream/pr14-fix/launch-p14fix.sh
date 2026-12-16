#!/bin/bash
# launch.sh SCRIPT ARGS...: start SCRIPT detached in ~/up-tp2/p14fix, its output in launch-<first arg>.log
cd ~/up-tp2/p14fix || exit 1
setsid nohup "./$1" "${@:2}" > "launch-$2.log" 2>&1 < /dev/null &
echo started
