#!/bin/bash
# Moves results from the old folder names to the current ones and creates the
# folders SLURM writes its logs to. Run it once from the repository root on every
# machine that still has the old folders (for example the cluster):
#
#   bash docs/move_old_results.sh
#
# Nothing is overwritten or deleted: an item that already exists at the new place
# stays where it is and is reported.
set -e
cd "$(dirname "$0")/.."

move_contents() {
    local src=$1 dst=$2 item target
    [ -d "$src" ] || return 0
    mkdir -p "$dst"
    for item in "$src"/*; do
        [ -e "$item" ] || continue
        target="$dst/$(basename "$item")"
        if [ -d "$item" ] && [ -d "$target" ]; then
            move_contents "$item" "$target"
        elif [ -e "$target" ]; then
            echo "SKIPPED (already exists): $target   <- $item"
        else
            mv "$item" "$target"
            echo "moved $item -> $target"
        fi
    done
    rmdir "$src" 2>/dev/null || true
}

old=All_Results_with_No_FocalLoss
# run.bat of swinunet spelled this folder without the second underscore
move_contents "models/swinunet/$old/swinunet/UDIADSBIB_MS" models/swinunet/Results/no_focal_loss/UDIADS_BIB_MS
for model in swinunet missformer sstrans; do
    dst=models/$model/Results/no_focal_loss
    # the SSTrans trainer always uses focal loss, only the folder name said otherwise
    [ $model = sstrans ] && dst=models/$model/Results
    move_contents "models/$model/$old/$model" "$dst"
    move_contents "$old/$model" "$dst"
    rmdir "models/$model/$old" 2>/dev/null || true
done
rmdir "$old" 2>/dev/null || true
move_contents models/sstrans/Results/no_focal_loss models/sstrans/Results
move_contents models/missformer/outputs models/missformer/Results/predictions

mkdir -p models/swinunet/Results/{diva,udiadsbib,udiadsbib_fs,a2} \
         models/swinunet/Results/no_focal_loss/UDIADS_BIB_MS/Syr341 \
         models/{missformer/Results/no_focal_loss,sstrans/Results}/{UDIADS_BIB_MS,UDIADS_BIB_FS,DIVAHISDB}
