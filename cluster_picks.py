#!/usr/bin/env python

'''
FMTOMO Teleseismic event clustering code
    Copyright (C) 2026 Yingbo Li

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
'''

import numpy as np
from clustering import *
import pandas as pd
from io import StringIO
import os

def cluster_picks(cluster_dest):
    ''' Generate clustered ttr files using output files produced by generate_clusters in generate_clusters.py

    cluster_dest | <str> | folder to save the clustered ttr files.
    '''
    # Ensure the clustered event directory exists.
    if not os.path.exists(cluster_dest):
        os.makedirs(cluster_dest,exist_ok=True)
    # Load event and cluster location data.
    df = pd.read_csv("clustering.csv")
    centers_df = pd.read_csv("centers.csv",index_col=0)
    # Group events by their assigned cluster.
    clusters = [(i,df_) for i,df_ in df.groupby("cluster_id")]
    # Iterate through the clusters.
    for cluster_id,cluster in clusters:
        # Identify the cluster centre.
        cluster_data = centers_df.loc[cluster_id]
        # Identify the ttr file paths for events belonging to this cluster.
        ttrs = cluster.ttr.to_list()
        # List to store "traveltimes" (relative arrival times; traveltimes is used here for simplicity) from each within-cluster event.
        tt_dicts = list()
        # List to store uncertainties on the "traveltimes" from each within-cluster event.
        u_tt_dicts = list()
        # Iterate through the ttr files.
        for ttr in ttrs:
            # Load pick data.
            picks_df = pd.read_csv(ttr,skiprows=3,names=["lat","lon","dep","tt","u_tt"],sep=r"\s+")
            picks_df["sta_id"] = picks_df.apply(lambda row : "#".join([str(row["lat"]),str(row["lon"]),str(row["dep"])]),axis=1)
            tt_dict = dict(picks_df[["sta_id","tt"]].to_numpy())
            u_tt_dict = dict(picks_df[["sta_id","u_tt"]].to_numpy())
            tt_dicts.append(tt_dict)
            u_tt_dicts.append(u_tt_dict)
        # Combine traveltimes using the mean-alignment overlapping method (described in the Supplementary Text).
        tt_recombine,_ = overlap_subsamples(tt_dicts.copy(),prioritize_overlap="most")
        # To combine uncertainties, just find arithmetic mean for each station.
        u_tt_recombine,_ = overlap_subsamples(u_tt_dicts.copy(),prioritize_overlap="most",align_means=False)
        # Construct dataframes for writing to FMTOMO ttr format.
        tt_df = pd.DataFrame.from_dict(tt_recombine,orient="index",columns=["tt"])
        u_tt_df = pd.DataFrame.from_dict(u_tt_recombine,orient="index",columns=["u_tt"])
        repick_df = tt_df.join(u_tt_df)
        repick_df[["lat","lon","dep"]] = [s.split("#") for s in list(repick_df.index)]
        ttr_ = StringIO()
        repick_df[["lat","lon","dep","tt","u_tt"]].to_csv(ttr_,header=None,index=None,sep="\t")
        ttr_.seek(0)
        ttr_str = ttr_.read()
        ttr_.close()
        ttr_out = [str(len(repick_df)),"\t".join(map(str,[cluster_data["lat"],cluster_data["lon"],cluster_data["dep"]])),"P",ttr_str]
        with open(os.path.join(cluster_dest,"cluster-"+str(cluster_id)),"w") as outfile:
            outfile.write("\n".join(ttr_out))
    return
