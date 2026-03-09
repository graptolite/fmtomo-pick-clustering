#!/usr/bin/env bash

# FMTOMO Teleseismic event clustering code
#     Copyright (C) 2026 Yingbo Li
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.
#
#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.

name=$1

srcfile="clustered_evs.tsv"
clusterfile="centers.csv"
clat=$2
clon=$3
height="8"
cpt_file=cluster.cpt
max_cluster=$(gmt info $srcfile -i2 -h1 -C -o1)
echo $max_cluster
gmt makecpt -T0/$(($max_cluster+5))/1 -Ccyclic -D -I > $cpt_file
gmt begin tele-events-$srcfile-$name pdf
    gmt coast -Rg -JA${clon}/${clat}/120/${height}c -W.5p,grey -Glightgrey -Bg -A1000 -Dc
    gmt plot $srcfile -S -C$cpt_file -W.4p,black -h1
    gmt plot -SE- -W1p,red << EOF
$clon $clat 54d
EOF
    gmt plot -Sx.2c -W1p,red -Gred << EOF
$clon $clat
EOF
gmt end

