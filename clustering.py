#!/usr/bin/env python3

import numpy as np
from itertools import combinations

'''
The data structure for samples used by this code is in the dictionary format {<key1>:value1,<key2>:value2,etc}, where each dictionary contains samplers with corresponding values. All samplers must have a unique id (key) that represents it across all samples. The code here is written for the purpose of earthquake pick data, with each sampler being a seismometer and the values being traveltime/arrival time picks.
'''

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



def demean(picks_dict):
    ''' Remove the mean from the values within a sample.

    picks_dict | <dict> {<station id>:<pick value>} | pick sample with format described above.

    Returns: <dict> {<station id>:<pick value>} | pick sample with mean of the pick values being zero.
    '''
    # Compute mean of the values.
    mu = np.mean(list(picks_dict.values()))
    # Remove the mean from each value.
    return {k:v-mu for k,v in picks_dict.items()}

def combine_subsample_pair(subs0,subs1,align_means=True):
    ''' Combine two (sub)samples after applying a static shift to the values of one sample to ensure overlap of the means of common samplers across the two subsamples. The arithmetic mean is computed for each sampler to combine the two subsamples. Common sampler mean alignment can also be turned off to just compute the arithmetic mean.

    subs0      | <dict> {<sampler>:<value>} | one sample with format described above.
    subs1      | <dict> {<sampler>:<value>} | another sample with format described above.
    align_mean | <bool>                     | whether to align the common sampler means of the two subsamples before computing the arithmetic mean for each sampler.

    Returns: <dict> {<sampler>:<value>} | combined sample.
    '''
    # Compute the static shift (to apply to subs1) necessary to align the means of common samplers between the two subsamples.
    if align_means:
        # Identify common samplers.
        overlap = set(subs0).intersection(set(subs1))
        # Compute means of the common samplers within each subsample.
        mu0 = np.mean([subs0[k] for k in overlap])
        mu1 = np.mean([subs1[k] for k in overlap])
        # Identify mean shift.
        d_mu = mu0 - mu1
    else:
        d_mu = 0
    # Align the means as requested.
    subs1_aligned = {k:v+d_mu for k,v in subs1.items()}
    subs_combined_ = {k:[v] for k,v in subs0.items()}
    # Identify the values associated with each sampler.
    for k,v in subs1_aligned.items():
        if k not in subs_combined_:
            subs_combined_[k] = list()
        subs_combined_[k].append(v)
    # Compute the arithmetic mean of the collection of values for each sampler.
    subs_combined = {k:np.mean(v) for k,v in subs_combined_.items()}
    return subs_combined

def overlap_subsamples(subsamples_,store=None,prioritize_overlap="most",align_means=True):
    ''' Combine subsamples into a singular sample through using a recursive approach.

    subsamples_        | <list> [<dict> {<sampler>:<value>}]    | collection of subsamples in the format described above
    store              | None or empty <list>                   | item to store successively combined subsample pairs within. Either None (no storage) or an empty list. The previously combined subsample pair is stored in this.
    prioritize_overlap | <str> out of {"most","least","random"} | how to order the combination of subsample pairs (under an iterative process where each combined subsample is returned to the collection of subsamples as a replacement for the two subsamples it represents). "most": combine subsample pairs with the greatest sampler overlap earlier, "least": combine subsample pairs with the least sampler overlap earlier, "random": combine random subsample pairs.
    align_means        | <bool>                                 | whether to align the common sampler means of a subsample pair before computing the arithmetic mean for each sampler.

    Returns: <dict> {<sampler>:<value>}, None or <list> [<dict> {<sampler>:<value>}]| combined sample and completed storage object.
    '''
    # Perform no subsample combining if only one subsample is provided.
    if len(subsamples_)==1:
        return subsamples_[0],subsamples_
    # Identify all non-repeating subsample pairings.
    pairs_to_check = list(combinations(range(len(subsamples_)),2))
    # Identify the number of common samplers associated with each pairing.
    n_overlaps = [len(set(subsamples_[i[0]]).intersection(set(subsamples_[i[1]]))) for i in pairs_to_check]
    # Identify the pair that has the greatest overlap to check whether common samplers exist or not.
    sorted_overlaps = [x for x in sorted(zip(n_overlaps,pairs_to_check),reverse=True) if x[0]>0]
    # If no overlaps exist in the subsample pair with the greatest number of common samplers, raise an error.
    if not len(sorted_overlaps):
        raise ValueError("Data failure: No overlaps found in any subsample combinations")
    # Mapping of the requested degree of overlap priority to the index of the subsample pairs sorted by number of common samplers.
    priority_idx = {"most":0,
                    "least":-1,
                    "random":np.random.randint(0,len(sorted_overlaps))}
    # Identify which subsample pair is to be combined/overlapped.
    priority_overlap = sorted_overlaps[priority_idx[prioritize_overlap]][1]
    subs0 = subsamples_[priority_overlap[0]]
    subs1 = subsamples_[priority_overlap[1]]
    # Combine the two subsamples.
    combined = combine_subsample_pair(subs0,subs1,align_means)
    # Remove the individual subsamples and replace with the combined (sub)sample.
    for i in sorted(priority_overlap,reverse=True):
        del subsamples_[i]
    subsamples_.append(combined)
    # Save the combined subsample if requested.
    if isinstance(store,list):
        best_combined = dict(list(sorted(combined.items())))
        if align_means:
            best_combined = demean(best_combined)
        store.append(best_combined)
    # Redo this process of combining subsamples, now with the already merged pair as another "subsample"
    if len(subsamples_) > 1:
        return overlap_subsamples(subsamples_,store,prioritize_overlap,align_means)
    else:
        # Once all subsamples have been combined, return this, alongside any stored combined subsample pairings.
        recombined = dict(list(sorted(combined.items())))
        if align_means:
            recombined = demean(recombined)
        return recombined,store
