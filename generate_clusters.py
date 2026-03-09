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

import shutil
import pandas as pd
import re
import os
from io import StringIO
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
import pyproj
import math
from numpy import sin,cos

def construct_source_df(sourcestele,ttrs_folder,min_picks=8,ignore_phases=[]):
    ''' Identify the locations of requested events (where the contents of sourcestele acts to make these requests. To ensure the phase ignore filter works correctly, the naming format of the ttr files must be "<identifier>.<phase>.ttr".

    sourcestele   | <str>          | path to FMTOMO format sourcestele.in used to identify the events of interest.
    ttrs_folder   | <str>          | path to the folder containing FMTOMO ttr pick files.
    min_picks     | <int>          | minimum number of picks for the events to cluster.
    ignore_phases | <list> [<str>] | list of phases to ignore. These phase names must correspond to those present in ttr file names.

    Returns: <pd.DataFrame> | dataframe containing the locations of events of interest.
    '''
    # Lists for storing event locations and ttr file paths for accepted events.
    locs = []
    ttr_fs = []
    # Identify events of interest in the sourcestele file.
    with open(sourcestele) as infile:
        srcs = infile.read().split("\n")[1:]
    # Iterate through events of interest.
    for src in srcs:
        # Identify location of ttr for event.
        ttr_f = re.split(r"\s+",src)[-1]
        ttr_f = os.path.join(ttrs_folder,ttr_f)
        # Identify phase of event.
        phase = ttr_f.split(".")[-2]
        # Check that the phase is not to be ignored.
        if phase not in ignore_phases:
            with open(ttr_f) as infile:
                lines = infile.read().split("\n")
                # Check that the number of picks for the active event is greater than or equal to the minimum requested.
                n = int(lines[0].strip())
                if n >= min_picks:
                    # Read and store the location.
                    loc = lines[1].strip()
                    locs.append(loc)
                    # Mark the ttr file (event) as accepted.
                    ttr_fs.append(ttr_f)
    # Compile event locations and ttr file paths into a dataframe.
    df = pd.read_csv(StringIO("\n".join(locs)),sep=r"\s+",names=["lat","lon","dep"])
    df["ttr"] = ttr_fs
    # Convert depth to height in meters.
    df["height"] = -df["dep"]*1e3
    return df

def azimuthal_coverage(lons,lats,clon,clat,ellipsoid="WGS84"):
    ''' Compute the the backazimuths from a distribution of events arriving to a central position.

    lons      | <list> [<float>] | ordered list of event longitudes.
    lats      | <list> [<float>] | ordered list of event latitudes.
    clon      | <float>          | longitude of the central position.
    clat      | <float>          | latitude of the central position.
    ellipsoid | <str>            | name ellipsoid key for use by pyproj in computing (back)azimuths.

    Returns: <list> [<float>] | list of backazimuths.
    '''
    # List to store backazimuths.
    bazs = []
    # Construct projection to compute backazimuths using.
    geodesic = pyproj.Geod(ellps=ellipsoid)
    for ev_lat,ev_lon in zip(lats,lons):
        # Compute (forward), backazimuth, (distance) between the event location and the central location. The parameters in brackets are ignored.
        _,baz,_ = geodesic.inv(ev_lon,ev_lat,clon,clat)
        # Store backazimuth.
        bazs.append(baz)
    return bazs

# Geocentric polar to geocentric cartesian under WGS84.
t = pyproj.Transformer.from_crs("EPSG:4326","EPSG:4978",always_xy=True)
# Geocentric cartesian to geocentric polar under WGS84.
t_inv = pyproj.Transformer.from_crs("EPSG:4978","EPSG:4326",always_xy=True)

def cluster(sourcestele,ttrs_folder,azi_bin_interval=10,clat=-54.63,clon=158.86,max_clusters=20,min_picks=1,ignore_phases=["PKP","PKIKP","PKiKP"]):
    ''' Cluster events (pick files) requested through the contents of an FMTOMO sourcestele file and with event locations specified through FMTOMO pick ttr file. The stopping condition here is a match between the discretised (to a specified level) azimuthal distribution of cluster centers and that of the unclustered event collection.

    sourcestele      | <str>          | path to FMTOMO format sourcestele.in used to identify the events of interest.
    ttrs_folder      | <str>          | path to the folder containing FMTOMO ttr pick files.
    azi_bin_interval | <float>        | width of azimuthal bins used to compute the quality of azimuthal coverage (sum of the number of bins in 360 degrees covered by at least one event.
    clon             | <float>        | longitude of the central position to compute the azimuthal distribution for.
    clat             | <float>        | latitude of the central position to compute the azimuthal distribution for.
    max_clusters     | <int>          | maximum number of cluster to try.
    min_picks        | <int>          | minimum number of picks for the events to cluster.
    ignore_phases    | <list> [<str>] | list of phases to ignore. These phase names must correspond to those present in ttr file names.
    '''
    # Construct location dataframe.
    df = construct_source_df(sourcestele,ttrs_folder,min_picks,ignore_phases)
    df["x"],df["y"],df["z"] = zip(*df.apply(lambda row : t.transform(row.lon,row.lat,row.height),axis=1))
    xyz = df[["x","y","z"]].to_numpy()
    # Identify the quality of azimuthal coverage (target_coverage_quality) of the unclustered events.
    azimuths_ini = azimuthal_coverage(df["lon"],df["lat"],clon,clat)
    azi_bins = np.arange(0,360+1,azi_bin_interval)
    n_evs,_ = np.histogram(azimuths_ini,azi_bins)
    target_coverage_quality = sum(n_evs>0)
    # List to store cluster id labels for each event.
    labels = list()
    # Iterate through the requested number of clusters.
    for n in range(1,max_clusters):
        # Generate clusters (in geocentric cartesian coordinates) using the K-means clustering method.
        ## N_init is the number of repeats from which the best cluster is to be selected.
        kmeans = KMeans(n,random_state=1,n_init=20)
        kmeans.fit(xyz)
        # Convert cluster centre coordinates from geocentric cartesian to geocentric polar.
        cluster_lons,cluster_lats,cluster_heights = t_inv.transform(*kmeans.cluster_centers_.T)
        # Compute the azimuthal coverage quality of the clustered events.
        azimuths = azimuthal_coverage(cluster_lons,cluster_lats,clon,clat)
        n_evs,_ = np.histogram(azimuths,azi_bins)
        coverage_quality = sum(n_evs>0)
        # Stop testing larger numbers of clusters is the coverage quality matches (or exceeds) the target.
        if coverage_quality >= target_coverage_quality:
            break
    # Generate dataframe of the cluster centres.
    cluster_df = pd.DataFrame().from_dict({"lon":cluster_lons,
                                           "lat":cluster_lats,
                                           "dep":cluster_heights/-1e3,
                                           })
    cluster_df.to_csv("centers.csv")
    # Generate GMT plottable dataset.
    symbols = ["a","c","d","g","h","i","n","s","t"]
    symbols = [s+"0.2c" for s in symbols]
    # Label each event by their assigned cluster.
    df["cluster_id"] = kmeans.labels_
    df["symbol"] = [symbols[i%len(symbols)] for i in kmeans.labels_]
    # Write minimised dataframe for GMT plotting.
    df[["lon","lat","cluster_id","symbol"]].to_csv("clustered_evs.tsv",index=None,sep="\t")
    # Write full dataframe for further analysis.
    df.sort_values("cluster_id").to_csv("clustering.csv",index=None)
    return
