#!/bin/sh
# Downloads the PKDD'99 Czech bank (Berka) files from a public GitHub mirror.
# The data is not stored in this repo.
set -e
mkdir -p data
BASE=https://raw.githubusercontent.com/zhouxu-ds/loan-default-prediction/main/data
for f in account loan trans district; do
  curl -sfL -o data/$f.asc $BASE/$f.asc
done
ls -l data
