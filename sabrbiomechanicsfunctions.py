import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import statsapi
import statistics
from pathlib import Path
import requests
#import pybaseball
from pybaseball import statcast
#import skfuzzy
#from scipy.optimize import differential_evolution
#from sklearn.metrics import calinski_harabasz_score
#from scipy.cluster.hierarchy import linkage
#from scipy.cluster.hierarchy import dendrogram
from sklearn.preprocessing import LabelEncoder
#from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
#from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
#from sklearn.metrics import adjusted_rand_score
#from sklearn.metrics import normalized_mutual_info_score
from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from lightgbm import early_stopping
from lightgbm import log_evaluation
from xgboost import XGBClassifier
#from sklearn.cluster import DBSCAN
#from sklearn.manifold import TSNE
from sklearn.metrics import f1_score
#from sklearn.metrics import confusion_matrix
#from scipy.cluster.hierarchy import fcluster
plt.style.use('ggplot')
import seaborn as sns
import time
import pickle


#data pull pitchers
def pull_bio_pitcher_statcast_data(start_date):

    file_path = Path('biomechanics_pitcher_stats_updated.parquet')
    
    if file_path.is_file():
        updated_bio_pitcher_data = pd.read_parquet(file_path)
        updated_bio_pitcher_data['game_date'] = pd.to_datetime(updated_bio_pitcher_data['game_date'])
    else:
        updated_bio_pitcher_data_unfiltered = statcast(start_date, pd.Timestamp.today().strftime('%Y-%m-%d'))
        updated_bio_pitcher_data_unfiltered['game_date'] = pd.to_datetime(updated_bio_pitcher_data_unfiltered['game_date'])
        games_per_pitcher = updated_bio_pitcher_data_unfiltered.groupby('pitcher')['game_pk'].nunique()
        qualifying_pitchers = games_per_pitcher[games_per_pitcher >= 25]
        qualifying_pitchers_sample = qualifying_pitchers.sample(frac=0.2)
        updated_bio_pitcher_data = updated_bio_pitcher_data_unfiltered[updated_bio_pitcher_data_unfiltered['pitcher'].isin(qualifying_pitchers_sample.index)]

    updated_bio_pitcher_data.to_parquet('biomechanics_pitcher_stats_updated.parquet')
    
    bio_pitcher_data = pd.concat([updated_bio_pitcher_data], axis=0)
    bio_pitcher_data = bio_pitcher_data.drop_duplicates(subset=['game_pk', 'pitcher', 'at_bat_number', 'pitch_number'])
    bio_pitcher_data = bio_pitcher_data.dropna(subset=['game_pk', 'pitcher'])
    bio_pitcher_data = bio_pitcher_data.sort_values(by=['game_pk', 'at_bat_number', 'pitch_number'])
    
    bio_pitcher_summary = (bio_pitcher_data.groupby('pitcher', as_index=False).agg(total_pitches=('pitch_number', 'size')))
    recent_bio_summary = (updated_bio_pitcher_data.groupby('pitcher', as_index=False).agg(recent_pitches=('pitch_number', 'size')))
    bio_pitcher_features = (bio_pitcher_summary.merge(recent_bio_summary, on='pitcher', how='left'))
    bio_pitcher_features = bio_pitcher_features.fillna(0)
    bio_pitcher_features['weight'] = 1 / (1 + np.exp(-(bio_pitcher_features['total_pitches'] - 250) / 50))
    bio_pitcher_data = bio_pitcher_data.merge(bio_pitcher_features, on='pitcher', how='left')
    
    return bio_pitcher_data

def pull_bio_hitter_statcast_data(start_date):

    file_path = Path('biomechanics_hitter_stats_updated.parquet')
    
    if file_path.is_file():
        updated_bio_hitter_data = pd.read_parquet(file_path)
        updated_bio_hitter_data['game_date'] = pd.to_datetime(updated_bio_hitter_data['game_date'])
    else:
        updated_bio_hitter_data_unfiltered = statcast(start_date, pd.Timestamp.today().strftime('%Y-%m-%d'))
        updated_bio_hitter_data_unfiltered['game_date'] = pd.to_datetime(updated_bio_hitter_data_unfiltered['game_date'])
        games_per_hitter = updated_bio_hitter_data_unfiltered.groupby('batter')['game_pk'].nunique()
        qualifying_hitters = games_per_hitter[games_per_hitter >= 60]
        qualifying_hitters_sample = qualifying_hitters.sample(frac=0.2)
        updated_bio_hitter_data = updated_bio_hitter_data_unfiltered[updated_bio_hitter_data_unfiltered['batter'].isin(qualifying_hitters_sample.index)]

    updated_bio_hitter_data.to_parquet('biomechanics_hitter_stats_updated.parquet')
    
    bio_hitter_data = pd.concat([updated_bio_hitter_data], 
                              #previous_pitcher_data, 
                              #check_bio_pitcher_archive_add], 
                                 axis=0)
    bio_hitter_data = bio_hitter_data.drop_duplicates(subset=['game_pk', 'batter', 'at_bat_number', 'pitch_number'])
    bio_hitter_data = bio_hitter_data.dropna(subset=['game_pk', 'batter'])
    bio_hitter_data = bio_hitter_data.sort_values(by=['game_pk', 'at_bat_number', 'pitch_number'])
    
    bio_hitter_summary = (bio_hitter_data.groupby('batter', as_index=False).agg(total_pitches=('pitch_number', 'size')))
    recent_bio_hitter_summary = (bio_hitter_data.groupby('batter', as_index=False).agg(recent_pitches=('pitch_number', 'size')))
    bio_hitter_features = (bio_hitter_summary
     .merge(recent_bio_hitter_summary, on='batter', how='left'))
    bio_hitter_features = bio_hitter_features.fillna(0)
    bio_hitter_features['weight'] = 1 / (1 + np.exp(-(bio_hitter_features['total_pitches'] - 250) / 50))
    bio_hitter_data = bio_hitter_data.merge(bio_hitter_features, on='batter', how='left')
    
    
    return bio_hitter_data

def pull_expanded_bio_hitter_statcast_data(start_date):

    file_path = Path('biomechanics_expanded_hitter_stats_updated.parquet')
    
    if file_path.is_file():
        expanded_bio_hitter_data = pd.read_parquet(file_path)
        expanded_bio_hitter_data['game_date'] = pd.to_datetime(expanded_bio_hitter_data['game_date'])
    else:
        expanded_bio_hitter_data = statcast(start_date, pd.Timestamp.today().strftime('%Y-%m-%d'))
        expanded_bio_hitter_data['game_date'] = pd.to_datetime(expanded_bio_hitter_data['game_date'])
        #games_per_hitter = expanded_bio_hitter_data_unfiltered.groupby('batter')['game_pk'].nunique()
        #qualifying_hitters = games_per_hitter[games_per_hitter >= 60]
        #qualifying_hitters_sample = qualifying_hitters.sample(frac=0.2)
        #expanded_bio_hitter_data = expanded_bio_hitter_data_unfiltered[expanded_bio_hitter_data_unfiltered['batter'].isin(qualifying_hitters_sample.index)]
        expanded_bio_hitter_data = expanded_bio_hitter_data[expanded_bio_hitter_data['game_type'] == 'R']
    expanded_bio_hitter_data.to_parquet('biomechanics_expanded_hitter_stats_updated.parquet')
    
    bio_hitter_data = pd.concat([expanded_bio_hitter_data], 
                              #previous_pitcher_data, 
                              #check_bio_pitcher_archive_add], 
                                 axis=0)
    bio_hitter_data = bio_hitter_data.drop_duplicates(subset=['game_pk', 'batter', 'at_bat_number', 'pitch_number'])
    bio_hitter_data = bio_hitter_data.dropna(subset=['game_pk', 'batter'])
    bio_hitter_data = bio_hitter_data.sort_values(by=['game_pk', 'at_bat_number', 'pitch_number'])
    
    bio_hitter_summary = (bio_hitter_data.groupby('batter', as_index=False).agg(total_pitches=('pitch_number', 'size')))
    recent_bio_hitter_summary = (bio_hitter_data.groupby('batter', as_index=False).agg(recent_pitches=('pitch_number', 'size')))
    bio_hitter_features = (bio_hitter_summary
     .merge(recent_bio_hitter_summary, on='batter', how='left'))
    bio_hitter_features = bio_hitter_features.fillna(0)
    bio_hitter_features['weight'] = 1 / (1 + np.exp(-(bio_hitter_features['total_pitches'] - 250) / 50))
    bio_hitter_data = bio_hitter_data.merge(bio_hitter_features, on='batter', how='left')
    
    return bio_hitter_data

def pull_mets_statcast_data():
    file_path = Path('mets_pitchers_calibration.parquet')
        
    if file_path.is_file():
        mets_pitchers_filtered = pd.read_parquet(file_path)
        mets_pitchers_filtered = mets_pitchers_filtered[mets_pitchers_filtered['game_type'] == 'R']
    else:
        mets_pitchers = statcast('2026-03-26', pd.Timestamp.today().strftime('%Y-%m-%d'))
        mets_pitchers_filtered = mets_pitchers[mets_pitchers['pitcher'].isin([681035, 690997, 621345, 596133])]
        mets_pitchers_filtered = mets_pitchers_filtered[mets_pitchers_filtered['game_type'] == 'R']
        
        mets_pitchers_filtered.to_parquet('mets_pitchers_calibration.parquet')
    return mets_pitchers_filtered

def add_team_segments(df, player_col, side):
    df = df.copy()
    df = df.sort_values([player_col, 'game_date', 'game_pk', 'at_bat_number']).reset_index(drop=True)
    
    df['team'] = np.where(
        df['inning_topbot'] == side,
        df['home_team'],
        df['away_team']
    )
    
    games_all = (
        df
        .groupby([player_col, 'game_date', 'game_pk'])['team']
        .first()
        .reset_index()
    )
    games_all = games_all.sort_values([player_col, 'game_date', 'game_pk']).reset_index(drop=True)
    games_all['prev_team'] = games_all.groupby(player_col)['team'].shift(1)
    games_all['team_changed'] = games_all['team'] != games_all['prev_team']    
    games_all['segment'] = games_all.groupby(player_col)['team_changed'].cumsum()

        
    df = df.merge(
        games_all[[player_col, 'game_pk', 'segment']],
        on=[player_col, 'game_pk'],
        how='left'
    )
    
    
    return df

def build_il_table(txns, player_ids, id_col, injured_list):
    player_ids = player_ids.copy()
    il_label_dict = {}
    il_candidates = [
        t for t in txns
        if injured_list in t.get('description', '').lower()
    ]
    for ids in player_ids:
        for ic in il_candidates:
            #print(ic)
            if ic.get('person', {}).get('id') != ids:
                continue
            if ids not in il_label_dict:
                il_label_dict[ids] = []
            if 'placed' in ic.get('description', '').lower():
                il_label_dict[ids].append({
                    'type': 'placed',
                    'date': ic['effectiveDate'],
                    'description': ic.get('description', '').lower()
                })
            elif 'activated' in ic.get('description', '').lower():
                il_label_dict[ids].append({
                    'type': 'activated',
                    'date': ic['effectiveDate'],
                    'description': ic.get('description', '').lower()
                })
            else:
                il_label_dict[ids].append({
                    'type': 'other',
                    'date': ic['effectiveDate'],
                    'description': ic.get('description', '').lower()
                    })
    rows = []
    for player_id, player_txns in il_label_dict.items():
        for txn in player_txns:
            row = {id_col: player_id}
            row.update(txn)
            rows.append(row)
    df = pd.DataFrame(rows)
    df = df.sort_values(by='date').reset_index(drop=True)
    df['injury_type'] = 'mechanical'
    df['lead_time_category'] = 0
    df['notes'] = 'none'
    df['source'] = 'statsapi'
    return df

def add_manual_rows(df, manual_rows):
    df = df.copy()
    manual_rows = manual_rows.copy()
    df = pd.concat([df, manual_rows], axis=0)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by='date').reset_index(drop=True)
    return df

def make_events(df, player_col):
    df = df.copy()
    df_place = df[df['type'] == 'placed'].drop_duplicates().reset_index(drop=True)
    df_place = df_place.sort_values([player_col, 'date'])
    df_place['event_number'] = df_place.groupby(player_col).cumcount()
    return df_place

def build_stints(df, id_col):
    df = df.copy()
    df_stint = df[df['type'] != 'other'].sort_values(by=[id_col, 'date'])
    df_stint['next_type'] = df_stint.groupby([id_col])['type'].shift(-1)
    df_stint['next_date'] = df_stint.groupby([id_col])['date'].shift(-1)    
    return df_stint

def build_appearances(df_bio, player_col_2, count_up, threshold):
    df_bio = df_bio.copy()

    df_bio_date = df_bio.groupby([player_col_2, 'game_date', 'game_pk']).size().reset_index(name=count_up).sort_values([player_col_2, 'game_date'])
    df_bio_date['appearance_gap'] = df_bio_date.groupby(player_col_2)['game_date'].diff().dt.days.fillna(0)
    
    df_bio_date['gap_start'] = df_bio_date.groupby([player_col_2])['game_date'].shift(1)
    bio_date_mask = df_bio_date['appearance_gap'] > threshold
    df_bio_date['long_gap'] = bio_date_mask
    df_bio_date['stretch'] = df_bio_date.groupby([player_col_2])['long_gap'].transform('cumsum')
    df_bio_date_filtered = df_bio_date[bio_date_mask]

    
    return df_bio_date_filtered, df_bio_date

def assign_il_segments(appearances, events, player_col, event_id_col):
    appearances = appearances.copy()
    events = events.copy()
    event_segment = events[[event_id_col, 'date']]
    placement_segment = event_segment.rename(columns={event_id_col: player_col, "date": "placement_date"})
    appearances_events_merged = pd.merge(appearances, placement_segment, on=player_col, how='left')
    appearances_events_merged['true/false'] = appearances_events_merged['placement_date'] < appearances_events_merged['game_date']
    appearances_events_merged['il_segment'] = appearances_events_merged.groupby([player_col, 'game_date', 'game_pk'])['true/false'].transform('sum')
    appearances_events_merged = appearances_events_merged.drop(columns=['placement_date', 'true/false'])
    appearances_events_merged = appearances_events_merged.drop_duplicates([player_col, 'game_pk']).reset_index(drop=True)
    
    return appearances_events_merged

def assign_roles(appearances, player_col, cutoff=40):
    appearances = appearances.copy()
    appearances['pitch_median'] = appearances.groupby([player_col, 'il_segment'])['pitches'].transform('median')
    starter_mask = appearances['pitch_median'] >= cutoff
    appearances['segment_role'] = np.where(starter_mask, 'starter', 'reliever')
    return appearances

def attach_roles(events, appearances, id_col, player_col):
    events = events.copy()
    appearances = appearances.copy()
    events = events.sort_values([id_col, 'date'])
    events['il_segment'] = events.groupby([id_col]).cumcount()
    appearances_dedupe = appearances[[player_col, 'il_segment', 'pitch_median', 'segment_role']].drop_duplicates().reset_index(drop=True)
    event_appearance_table = pd.merge(events, appearances_dedupe, left_on=[id_col, 'il_segment'], right_on=[player_col, 'il_segment'], how='left')
    event_appearance_table = event_appearance_table.drop(columns=[player_col])
    return event_appearance_table, appearances_dedupe

def prepare_drift_data(df, player_col, metric, group_col, junk=None, min_count=50):
    df = df.copy()
    if junk is None:
        junk_mask = (df[group_col].isna())
    else:
        junk_mask = (df[group_col].isin(junk)) | (df[group_col].isna())
    drift_appearances = df[~junk_mask].dropna(subset=[metric]).reset_index(drop=True)
    drift_appearances['pitch_type_count'] = drift_appearances.groupby([player_col, group_col])[metric].transform('size')
    drift_appearances = drift_appearances[drift_appearances['pitch_type_count'] >= min_count].reset_index(drop=True)
    drift_appearances = drift_appearances.drop(columns=['pitch_type_count'])
    
    drift_appearances = (drift_appearances.sort_values([player_col, 'game_date', 'game_pk', 'at_bat_number', 'pitch_number']).assign(season_pitch_index=lambda x: x.groupby([player_col]).cumcount() + 1)).reset_index(drop=True)
    drift_appearances['type_mean_metric'] = drift_appearances.groupby([player_col, group_col])[metric].transform('mean')
    drift_appearances['adj_metric'] = drift_appearances[metric] - drift_appearances['type_mean_metric']

    return drift_appearances

def create_drift_metric(df, player_col, metric, W, G, B, prefix):
    df = df.copy()
    df[prefix + '_test_mean'] = df.groupby(player_col)[metric].transform(lambda x: x.rolling(W).mean())
    df[prefix + '_baseline_mean'] = df.groupby(player_col)[metric].transform(lambda x: x.rolling(B).mean().shift(W + G))
    df[prefix + '_baseline_SD'] = df.groupby(player_col)[metric].transform(lambda x: x.rolling(B).std().shift(W + G))
    df[prefix + '_drift_score'] = (df[prefix + '_test_mean'] - df[prefix + '_baseline_mean']) / (df[prefix + '_baseline_SD'] / np.sqrt(W))
    return df

def df_create_stretch_segment(df, player_col, metric, W, G, B, prefix):
    df = df.copy()
    calc_number = W+G+B-1
    df = df.sort_values(by=[player_col, metric]).reset_index(drop=True)
    df[prefix + '_stretch_start'] = df.groupby(player_col)['stretch'].shift(calc_number)
    df[prefix + '_segment_start'] = df.groupby(player_col)['segment'].shift(calc_number)
    segment_stretch_mask = ((df['stretch'] != df[prefix + '_stretch_start']) | (df['segment'] != df[prefix + '_segment_start'])) & (df[prefix + '_stretch_start'].notna())
    df[prefix + '_crosses_break'] = segment_stretch_mask
    return df

def find_usable_events(df, metric, player_col):
    df = df.copy()
    il_date_mask = (df['game_date'] <= df['il_date'])
    df_filtered = df[il_date_mask]
    df_filtered = df_filtered.sort_values(metric)
    df_find_usable = df_filtered.groupby([player_col, 'il_date']).tail(1)
    segment_role_mask = df_find_usable['segment_role'] == 'starter'
    df_find_usable['drift_score'] = np.where(segment_role_mask, df_find_usable['sp_drift_score'], df_find_usable['rp_drift_score'])
    df_find_usable['crosses_break'] = np.where(segment_role_mask, df_find_usable['sp_crosses_break'], df_find_usable['rp_crosses_break'])
    usable_mask = (df_find_usable['drift_score'].notna())
    df_usable = df_find_usable[usable_mask]
    return df_usable

def find_usable_hitter_events(df, metric, player_col):
    df = df.copy()
    il_date_mask = (df['game_date'] <= df['il_date'])
    df_filtered = df[il_date_mask]
    df_filtered = df_filtered.sort_values(metric)
    df_hitter_usable = df_filtered.groupby([player_col, 'il_date']).tail(1)
    df_hitter_usable['drift_score'] = df_hitter_usable['h_drift_score']
    df_hitter_usable['crosses_break'] =df_hitter_usable['h_crosses_break']
    hitter_usable_mask = (df_hitter_usable['h_drift_score'].notna())
    df_hitter_usable = df_hitter_usable[hitter_usable_mask]
    return df_hitter_usable

def find_healthy_window(df, order_col, player_col, mask_col, injured_player_list):
    df=df.copy()
    injured_players_mask = df[player_col].isin(injured_player_list[mask_col])
    healthy_players = df[~injured_players_mask].reset_index(drop=True)
    healthy_segment_role_mask = healthy_players['segment_role'] == 'starter'
    healthy_players['drift_score'] = np.where(healthy_segment_role_mask, healthy_players['sp_drift_score'], healthy_players['rp_drift_score'])
    healthy_players['crosses_break'] = np.where(healthy_segment_role_mask, healthy_players['sp_crosses_break'], healthy_players['rp_crosses_break'])
    healthy_usable_mask = (healthy_players['drift_score'].notna())
    healthy_players_usable = healthy_players[healthy_usable_mask]
    healthy_players_usable = healthy_players_usable.sort_values(by=[player_col, order_col])
    df_healthy = healthy_players_usable.groupby([player_col]).sample(random_state=54321, n=1)
    return df_healthy

def find_healthy_window_all(df, order_col, player_col, mask_col, injured_player_list):
    df=df.copy()
    injured_players_mask = df[player_col].isin(injured_player_list[mask_col])
    healthy_players = df[~injured_players_mask].reset_index(drop=True)
    healthy_segment_role_mask = healthy_players['segment_role'] == 'starter'
    healthy_players['drift_score'] = np.where(healthy_segment_role_mask, healthy_players['sp_drift_score'], healthy_players['rp_drift_score'])
    healthy_players['crosses_break'] = np.where(healthy_segment_role_mask, healthy_players['sp_crosses_break'], healthy_players['rp_crosses_break'])
    healthy_usable_mask = (healthy_players['drift_score'].notna())
    healthy_players_usable = healthy_players[healthy_usable_mask]
    healthy_players_usable = healthy_players_usable.sort_values(by=[player_col, order_col])
    healthy_players_usable['window_count'] = healthy_players_usable.groupby([player_col, 'segment_role'])[order_col].cumcount(ascending=False)    
    healthy_players_count_mask = ((healthy_players_usable['segment_role'] == 'starter') & (healthy_players_usable['window_count'] % 150 == 0)) | ((healthy_players_usable['segment_role'] == 'reliever') & (healthy_players_usable['window_count'] % 75 == 0))
    healthy_players_usable = healthy_players_usable[healthy_players_count_mask].copy()
    healthy_segment_role_mask = healthy_players_usable['segment_role'] == 'starter'
    healthy_players_usable['window_number'] = np.where(healthy_segment_role_mask, healthy_players_usable['window_count'] // 150, healthy_players_usable['window_count'] // 75)
    return healthy_players_usable

def find_healthy_hitter_window(df, order_col, player_col, mask_col, injured_player_list, div_num):
    df=df.copy()
    injured_players_mask = df[player_col].isin(injured_player_list[mask_col])
    healthy_hitter_players = df[~injured_players_mask].reset_index(drop=True)
    healthy_hitter_players['drift_score'] = healthy_hitter_players['h_drift_score']
    healthy_hitter_players['crosses_break'] = healthy_hitter_players['h_crosses_break']
    healthy_hitter_usable_mask = (healthy_hitter_players['drift_score'].notna())
    healthy_hitter_players_usable = healthy_hitter_players[healthy_hitter_usable_mask]
    healthy_hitter_players_usable = healthy_hitter_players_usable.sort_values(by=[player_col, order_col])
    healthy_hitter_players_usable['window_count'] = healthy_hitter_players_usable.groupby([player_col])[order_col].cumcount(ascending=False)    
    keep_mask = healthy_hitter_players_usable['window_count'] % 50 == 0
    healthy_hitter_players_usable = healthy_hitter_players_usable[keep_mask].copy()
    healthy_hitter_players_usable['window_number'] = healthy_hitter_players_usable['window_count'] // 50
    return df_hitter_healthy

def find_healthy_hitter_window_all(df, order_col, player_col, mask_col, injured_player_list):
    df=df.copy()
    injured_players_mask = df[player_col].isin(injured_player_list[mask_col])
    healthy_hitter_players = df[~injured_players_mask].reset_index(drop=True)
    healthy_hitter_players['drift_score'] = healthy_hitter_players['h_drift_score']
    healthy_hitter_players['crosses_break'] = healthy_hitter_players['h_crosses_break']
    healthy_hitter_usable_mask = (healthy_hitter_players['drift_score'].notna())
    healthy_hitter_players_usable = healthy_hitter_players[healthy_hitter_usable_mask]
    healthy_hitter_players_usable = healthy_hitter_players_usable.sort_values(by=[player_col, order_col])
    healthy_hitter_players_usable['window_count'] = healthy_hitter_players_usable.groupby([player_col])[order_col].cumcount(ascending=False)
    keep_mask = healthy_hitter_players_usable['window_count'] % 50 == 0
    healthy_hitter_players_usable = healthy_hitter_players_usable[keep_mask].copy()
    healthy_hitter_players_usable['window_number'] = healthy_hitter_players_usable['window_count'] // 50
    return healthy_hitter_players_usable

def create_role_drift_columns(df):
    df = df.copy()
    wobble_segment_role_mask = df['segment_role'] == 'starter'
    df['drift_score'] = np.where(wobble_segment_role_mask, df['sp_drift_score'], df['rp_drift_score'])
    df['crosses_break'] = np.where(wobble_segment_role_mask, df['sp_crosses_break'], df['rp_crosses_break'])
    wobble_usable_mask = (df['drift_score'].notna())
    df_wobble = df[wobble_usable_mask]
    wobble_unflagged_mask = df_wobble['crosses_break'] == False
    df_wobble_unflagged = df_wobble[wobble_unflagged_mask]
    return df_wobble_unflagged

def create_hitter_drift_columns(df):
    df = df.copy()
    df['drift_score'] =  df['h_drift_score']
    df['crosses_break'] = df['h_crosses_break']
    wobble_usable_mask = (df['drift_score'].notna())
    df_wobble = df[wobble_usable_mask]
    wobble_unflagged_mask = df_wobble['crosses_break'] == False
    df_wobble_unflagged = df_wobble[wobble_unflagged_mask]
    return df_wobble_unflagged

def build_buffer_table(days, events_table, il_table, appearance_table, healthy_table, player_col, il_player_col):
    events_table = events_table.copy()
    il_table = il_table.copy()
    healthy_table = healthy_table.copy()
    seven_days = pd.Timedelta(days=days)
    buffer_placement = events_table[[player_col, 'il_date']]
    buffer_placement['buffer_start_date'] = buffer_placement['il_date'] - seven_days
    buffer_placement = buffer_placement.rename(columns={"il_date": "buffer_end_date"})

    il_table = il_table.rename(columns={il_player_col: player_col})
    activation_mask = il_table['type'] == 'activated'
    df_il_activation = il_table[activation_mask]
    activations_games = pd.merge(appearance_table, df_il_activation, on=[player_col], how='left') 

    game_act_mask = activations_games['game_date'] >= activations_games['date']
    activations_games = activations_games[game_act_mask]
    activations_games_first = activations_games.groupby([player_col, 'date'])['game_date'].min().reset_index()
    activations_games_first = activations_games_first.rename(columns={"game_date": "buffer_start_date"})
    activations_games_first['buffer_end_date'] = activations_games_first['buffer_start_date'] + seven_days
    buffer_activation = activations_games_first[[player_col, 'buffer_start_date', 'buffer_end_date']]
    
    buffer_healthy = healthy_table[[player_col, 'game_date']]
    buffer_healthy['buffer_start_date'] = buffer_healthy['game_date'] - seven_days
    buffer_healthy = buffer_healthy.rename(columns={"game_date": "buffer_end_date"})

    df_buffer = pd.concat([buffer_placement, buffer_activation, buffer_healthy], axis=0).reset_index(drop=True)
    
    return df_buffer

def build_hitter_buffer_table(events_table, il_table, appearance_table, healthy_table, player_col, il_player_col):
    events_table = events_table.copy()
    il_table = il_table.copy()
    healthy_table = healthy_table.copy()

    buffer_placement = events_table[[player_col, 'il_date']]
    buffer_placement = pd.merge(buffer_placement, appearance_table, on=[player_col], how='left') 
    buffer_mask = buffer_placement['game_date'] <= buffer_placement['il_date']
    buffer_placement = buffer_placement[buffer_mask]
    max_game_date = (buffer_placement.groupby([player_col, 'il_date'])['game_number'].max() - 5).clip(lower=0).reset_index()
    appearance_buffer = pd.merge(max_game_date, appearance_table[[player_col, 'game_number', 'game_date']], on=[player_col, 'game_number'], how='left') 
    appearance_buffer = appearance_buffer.rename(columns={"game_date": "buffer_start_date", "il_date": "buffer_end_date"})
    appearance_buffer = appearance_buffer[[player_col, 'buffer_start_date', 'buffer_end_date']]

    il_table = il_table.rename(columns={il_player_col: player_col})
    activation_mask = il_table['type'] == 'activated'
    df_il_activation = il_table[activation_mask]
    activations_games = pd.merge(appearance_table, df_il_activation, on=[player_col], how='left') 

    game_act_mask = activations_games['game_date'] >= activations_games['date']
    activations_games = activations_games[game_act_mask]
    activations_games_first = activations_games.groupby([player_col, 'date'])['game_number'].min().reset_index()
    activations_games_first = activations_games_first.rename(columns={"game_number": "first_game"})
    last_games = appearance_table.groupby(player_col)['game_number'].max().reset_index(name='last_game') 
    activations_games_first = pd.merge(activations_games_first, last_games, on=[player_col], how='left')
    activations_games_first['end_game'] = np.minimum(activations_games_first['first_game'] + 5, activations_games_first['last_game']) 
    activation_buffer = pd.merge(activations_games_first, appearance_table[[player_col, 'game_number', 'game_date']], left_on=[player_col, 'first_game'], right_on=[player_col, 'game_number'], how='left') 
    activation_buffer = activation_buffer.rename(columns={"game_date": "buffer_start_date"})
    activation_buffer = pd.merge(activation_buffer, appearance_table[[player_col, 'game_number', 'game_date']], left_on=[player_col, 'end_game'], right_on=[player_col, 'game_number'], how='left') 
    activation_buffer = activation_buffer.rename(columns={"game_date": "buffer_end_date"})
    buffer_activation = activation_buffer[[player_col, 'buffer_start_date', 'buffer_end_date']]
        
    buffer_healthy = pd.merge(healthy_table[[player_col, 'game_date']], appearance_table, on=[player_col, 'game_date'], how='left')
    healthy_max_game_date = (buffer_healthy.groupby([player_col, 'game_date'])['game_number'].max() - 5).clip(lower=0).reset_index()    
    healthy_max_game_date = healthy_max_game_date.rename(columns={"game_date": "buffer_end_date"})

    buffer_healthy = pd.merge(healthy_max_game_date, appearance_table[[player_col, 'game_number', 'game_date']], on=[player_col, 'game_number'], how='left')
    buffer_healthy = buffer_healthy.rename(columns={"game_date": "buffer_start_date"})
    buffer_healthy = buffer_healthy[[player_col, 'buffer_start_date', 'buffer_end_date']]

    df_buffer = pd.concat([appearance_buffer, buffer_activation, buffer_healthy], axis=0).reset_index(drop=True)
    
    return df_buffer

def build_wobble(df, df_wobble_unflagged, usable_table, healthy_table, player_col, suffix, max_count, min_count):
    df = df.copy()
    df_wobble_unflagged = df_wobble_unflagged.copy()
    healthy_table = healthy_table.copy()
    usable_table = usable_table.copy()
    in_buffer_mask = (df['game_date'] >= df['buffer_start_date']) & (df['game_date'] <= df['buffer_end_date'])
    df['any_in_buffer'] = in_buffer_mask
    df_collapsed = df.groupby('wobble_id')['any_in_buffer'].any().reset_index(name='in_buffer')
    df_merge_flagged = pd.merge(df_wobble_unflagged, df_collapsed, on='wobble_id', how='left')
    wobble_eligible = df_merge_flagged[df_merge_flagged['in_buffer'] == False]
    wobble_eligible_scores = wobble_eligible.groupby([player_col, 'segment_role'])['drift_score'].agg(wobble_count='count', wobble_mean='mean', wobble_std='std').reset_index()
    df_healthy_wobble = pd.merge(healthy_table, wobble_eligible_scores, on=[player_col, 'segment_role'], how='left')
    df_usable_wobble = pd.merge(usable_table, wobble_eligible_scores, on=[player_col, 'segment_role'], how='left')
    minimum_healthy_metric_mask = df_healthy_wobble['segment_role'] == 'starter'
    minimum_usable_metric_mask = df_usable_wobble['segment_role'] == 'starter'

    df_healthy_wobble['minimum_' + suffix] = np.where(minimum_healthy_metric_mask, max_count, min_count)
    df_usable_wobble['minimum_' + suffix] = np.where(minimum_usable_metric_mask, max_count, min_count)

    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    df_healthy_wobble['meets_minimum'] = healthy_meets_minimum_mask

    usable_meets_minimum_mask = df_usable_wobble['wobble_count'] >= df_usable_wobble['minimum_' + suffix]
    df_usable_wobble['meets_minimum'] = usable_meets_minimum_mask
    
    return df_usable_wobble, df_healthy_wobble

def build_healthy_window_wobble(df_wobble_unflagged, healthy_table, player_col, suffix, max_count, min_count):
    df_wobble_unflagged = df_wobble_unflagged.copy()
    healthy_table = healthy_table.copy()
    window_wobbles = []
    for row in healthy_table.itertuples():
        player_id = getattr(row, player_col)
        segment_role = row.segment_role
        game_date = row.game_date
        window_number = row.window_number
        buffer_start = game_date - pd.Timedelta(days=7)
        pitcher_role_mask = (df_wobble_unflagged[player_col] == player_id) & (df_wobble_unflagged['segment_role'] == segment_role)
        df_wobble_unflagged_filter = df_wobble_unflagged[pitcher_role_mask]
        in_buffer_mask = (df_wobble_unflagged_filter['game_date'] >= buffer_start) & (df_wobble_unflagged_filter['game_date'] <= game_date)
        wobble_id_list = df_wobble_unflagged_filter[in_buffer_mask]['wobble_id'].unique()
        wobble_eligible = ~df_wobble_unflagged_filter['wobble_id'].isin(wobble_id_list)
        df_wobble_unflagged_filter_filter = df_wobble_unflagged_filter[wobble_eligible]
        wobble_eligible_scores = df_wobble_unflagged_filter_filter['drift_score'].agg(['count', 'mean', 'std'])
        window_wobbles.append({player_col: player_id, 'window_number': window_number, 'segment_role': segment_role, 'wobble_count': wobble_eligible_scores['count'], 'wobble_mean': wobble_eligible_scores['mean'], 'wobble_std': wobble_eligible_scores['std']})
    df_window_wobbles = pd.DataFrame(window_wobbles)
    df_healthy_wobble = pd.merge(healthy_table, df_window_wobbles, on=[player_col, 'segment_role', 'window_number'], how='left')
    minimum_healthy_metric_mask = df_healthy_wobble['segment_role'] == 'starter'

    df_healthy_wobble['minimum_' + suffix] = np.where(minimum_healthy_metric_mask, max_count, min_count)

    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    df_healthy_wobble['meets_minimum'] = healthy_meets_minimum_mask

    
    return df_healthy_wobble

def build_hitter_wobble(df, df_wobble_unflagged, usable_table, healthy_table, player_col, suffix, min_count):
    df = df.copy()
    df_wobble_unflagged = df_wobble_unflagged.copy()
    healthy_table = healthy_table.copy()
    usable_table = usable_table.copy()
    in_buffer_mask = (df['game_date'] >= df['buffer_start_date']) & (df['game_date'] <= df['buffer_end_date'])
    df['any_in_buffer'] = in_buffer_mask
    df_collapsed = df.groupby('wobble_id')['any_in_buffer'].any().reset_index(name='in_buffer')
    df_merge_flagged = pd.merge(df_wobble_unflagged, df_collapsed, on='wobble_id', how='left')
    wobble_eligible = df_merge_flagged[df_merge_flagged['in_buffer'] == False]
    wobble_eligible_scores = wobble_eligible.groupby([player_col])['h_drift_score'].agg(wobble_count='count', wobble_mean='mean', wobble_std='std').reset_index()
    df_healthy_wobble = pd.merge(healthy_table, wobble_eligible_scores, on=[player_col], how='left')
    df_usable_wobble = pd.merge(usable_table, wobble_eligible_scores, on=[player_col], how='left')

    df_healthy_wobble['minimum_' + suffix] = min_count
    df_usable_wobble['minimum_' + suffix] = min_count

    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    df_healthy_wobble['meets_minimum'] = healthy_meets_minimum_mask

    usable_meets_minimum_mask = df_usable_wobble['wobble_count'] >= df_usable_wobble['minimum_' + suffix]
    df_usable_wobble['meets_minimum'] = usable_meets_minimum_mask
    
    return df_usable_wobble, df_healthy_wobble

def build_hitter_healthy_window_wobble(df_wobble_unflagged, healthy_table, appearance_table, player_col, suffix, min_count):
    df_wobble_unflagged = df_wobble_unflagged.copy()
    healthy_table = healthy_table.copy()
    window_wobbles = []
    for row in healthy_table.itertuples():
        player_id = getattr(row, player_col)
        game_date = row.game_date
        window_number = row.window_number
        appearance_mask = (appearance_table[player_col] == player_id) & (appearance_table['game_date'] == game_date)
        healthy_rows = appearance_table[appearance_mask]
        window_game_number = healthy_rows['game_number'].iloc[0]
        buffer_game_number = window_game_number -5
        buffer_start_mask = (appearance_table[player_col] == player_id) & (appearance_table['game_number'] == buffer_game_number)
        buffer_start = appearance_table[buffer_start_mask]['game_date'].iloc[0]
        player_role_mask = (df_wobble_unflagged[player_col] == player_id)
        df_wobble_unflagged_filter = df_wobble_unflagged[player_role_mask]
        in_buffer_mask = (df_wobble_unflagged_filter['game_date'] >= buffer_start) & (df_wobble_unflagged_filter['game_date'] <= game_date)
        wobble_id_list = df_wobble_unflagged_filter[in_buffer_mask]['wobble_id'].unique()
        wobble_eligible = ~df_wobble_unflagged_filter['wobble_id'].isin(wobble_id_list)
        df_wobble_unflagged_filter_filter = df_wobble_unflagged_filter[wobble_eligible]
        wobble_eligible_scores = df_wobble_unflagged_filter_filter['h_drift_score'].agg(['count', 'mean', 'std'])
        window_wobbles.append({player_col: player_id, 'window_number': window_number, 'wobble_count': wobble_eligible_scores['count'], 'wobble_mean': wobble_eligible_scores['mean'], 'wobble_std': wobble_eligible_scores['std']})
    df_window_wobbles = pd.DataFrame(window_wobbles)
    df_healthy_wobble = pd.merge(healthy_table, df_window_wobbles, on=[player_col, 'window_number'], how='left')

    df_healthy_wobble['minimum_' + suffix] = min_count

    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    df_healthy_wobble['meets_minimum'] = healthy_meets_minimum_mask

    return df_healthy_wobble

def score_hits(df_usable_wobble, df_healthy_wobble, suffix, threshold):
    df_usable_wobble = df_usable_wobble.copy()
    df_healthy_wobble = df_healthy_wobble.copy()
    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    usable_meets_minimum_mask = df_usable_wobble['wobble_count'] >= df_usable_wobble['minimum_' + suffix]
    
    usable_wobble_minimum = df_usable_wobble[usable_meets_minimum_mask].copy()
    healthy_wobble_minimum = df_healthy_wobble[healthy_meets_minimum_mask].copy()

    usable_hit_mask = np.abs(usable_wobble_minimum['drift_score'] -  usable_wobble_minimum['wobble_mean']) >= usable_wobble_minimum['wobble_std'] * threshold
    healthy_hit_mask = np.abs(healthy_wobble_minimum['drift_score'] -  healthy_wobble_minimum['wobble_mean']) >= healthy_wobble_minimum['wobble_std'] * threshold
    usable_wobble_minimum['hit'] = usable_hit_mask
    healthy_wobble_minimum['hit'] = healthy_hit_mask

    healthy_row_size = healthy_wobble_minimum.groupby('segment_role').size()
    healthy_hit_count = healthy_wobble_minimum.groupby('segment_role')['hit'].sum()
    healthy_nonhit_count = healthy_row_size - healthy_hit_count

    usable_row_size = usable_wobble_minimum.groupby('segment_role').size()
    usable_hit_count = usable_wobble_minimum.groupby('segment_role')['hit'].sum()
    usable_nonhit_count = usable_row_size - usable_hit_count
        
    starter_fisher_test = stats.fisher_exact([[usable_hit_count['starter'], usable_nonhit_count['starter']], [healthy_hit_count['starter'], healthy_nonhit_count['starter']]], alternative='greater')
    reliever_fisher_test = stats.fisher_exact([[usable_hit_count['reliever'], usable_nonhit_count['reliever']], [healthy_hit_count['reliever'], healthy_nonhit_count['reliever']]], alternative='greater')
    
    return usable_wobble_minimum, healthy_wobble_minimum, starter_fisher_test, reliever_fisher_test

def score_hits_draws(df_usable_wobble, df_healthy_wobble, suffix, threshold):
    df_usable_wobble = df_usable_wobble.copy()
    df_healthy_wobble = df_healthy_wobble.copy()
    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    usable_meets_minimum_mask = df_usable_wobble['wobble_count'] >= df_usable_wobble['minimum_' + suffix]
    
    usable_wobble_minimum = df_usable_wobble[usable_meets_minimum_mask].copy()
    healthy_wobble_minimum = df_healthy_wobble[healthy_meets_minimum_mask].copy()

    usable_hit_mask = np.abs(usable_wobble_minimum['drift_score'] -  usable_wobble_minimum['wobble_mean']) >= usable_wobble_minimum['wobble_std'] * threshold
    healthy_hit_mask = np.abs(healthy_wobble_minimum['drift_score'] -  healthy_wobble_minimum['wobble_mean']) >= healthy_wobble_minimum['wobble_std'] * threshold
    usable_wobble_minimum['hit'] = usable_hit_mask
    healthy_wobble_minimum['hit'] = healthy_hit_mask



    usable_row_size = usable_wobble_minimum.groupby('segment_role').size()
    usable_hit_count = usable_wobble_minimum.groupby('segment_role')['hit'].sum()
    usable_nonhit_count = usable_row_size - usable_hit_count
    
    rng = np.random.default_rng(54321)
    starter_p_values = []
    reliever_p_values = []
    for _ in range(1000):
        draw = healthy_wobble_minimum.groupby('pitcher').sample(n=1, random_state=rng)
        healthy_row_size = draw.groupby('segment_role').size()
        healthy_hit_count = draw.groupby('segment_role')['hit'].sum()
        healthy_nonhit_count = healthy_row_size - healthy_hit_count
        starter_fisher_test = stats.fisher_exact([[usable_hit_count['starter'], usable_nonhit_count['starter']], [healthy_hit_count['starter'], healthy_nonhit_count['starter']]], alternative='greater')
        starter_p_values.append(starter_fisher_test.pvalue)
        reliever_fisher_test = stats.fisher_exact([[usable_hit_count['reliever'], usable_nonhit_count['reliever']], [healthy_hit_count['reliever'], healthy_nonhit_count['reliever']]], alternative='greater')
        reliever_p_values.append(reliever_fisher_test.pvalue)
    starter_p_values_array = np.array(starter_p_values)
    reliever_p_values_array = np.array(reliever_p_values)
    starter_p_values_dict = {'starter_p_value_median': np.median(starter_p_values_array),
                     'starter_p_value_min': np.min(starter_p_values_array),
                     'starter_p_value_max': np.max(starter_p_values_array),
                     'starter_p_value_share': np.mean(starter_p_values_array < 0.017)
                    }
    reliever_p_values_dict = {'reliever_p_value_median': np.median(reliever_p_values_array),
                    'reliever_p_value_min': np.min(reliever_p_values_array),
                    'reliever_p_value_max': np.max(reliever_p_values_array),
                    'reliever_p_value_share': np.mean(reliever_p_values_array < 0.017)
                }
    
    return usable_wobble_minimum, healthy_wobble_minimum, starter_p_values_array, reliever_p_values_array, starter_p_values_dict, reliever_p_values_dict

def score_hitter_hits(df_usable_wobble, df_healthy_wobble, suffix, threshold):
    df_usable_wobble = df_usable_wobble.copy()
    df_healthy_wobble = df_healthy_wobble.copy()
    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    usable_meets_minimum_mask = df_usable_wobble['wobble_count'] >= df_usable_wobble['minimum_' + suffix]
    
    usable_wobble_minimum = df_usable_wobble[usable_meets_minimum_mask].copy()
    healthy_wobble_minimum = df_healthy_wobble[healthy_meets_minimum_mask].copy()

    usable_hit_mask = np.abs(usable_wobble_minimum['drift_score'] -  usable_wobble_minimum['wobble_mean']) >= usable_wobble_minimum['wobble_std'] * threshold
    healthy_hit_mask = np.abs(healthy_wobble_minimum['drift_score'] -  healthy_wobble_minimum['wobble_mean']) >= healthy_wobble_minimum['wobble_std'] * threshold
    usable_wobble_minimum['hit'] = usable_hit_mask
    healthy_wobble_minimum['hit'] = healthy_hit_mask

    healthy_row_size = len(healthy_wobble_minimum)
    healthy_hit_count = healthy_wobble_minimum['hit'].sum()
    healthy_nonhit_count = healthy_row_size - healthy_hit_count

    usable_row_size = len(usable_wobble_minimum)
    usable_hit_count = usable_wobble_minimum['hit'].sum()
    usable_nonhit_count = usable_row_size - usable_hit_count
        
    hitter_fisher_test = stats.fisher_exact([[usable_hit_count, usable_nonhit_count], [healthy_hit_count, healthy_nonhit_count]], alternative='greater')
    
    return usable_wobble_minimum, healthy_wobble_minimum, hitter_fisher_test

def score_hitter_hits_draws(df_usable_wobble, df_healthy_wobble, suffix, threshold):
    df_usable_wobble = df_usable_wobble.copy()
    df_healthy_wobble = df_healthy_wobble.copy()
    healthy_meets_minimum_mask = df_healthy_wobble['wobble_count'] >= df_healthy_wobble['minimum_' + suffix]
    usable_meets_minimum_mask = df_usable_wobble['wobble_count'] >= df_usable_wobble['minimum_' + suffix]
    
    usable_wobble_minimum = df_usable_wobble[usable_meets_minimum_mask].copy()
    healthy_wobble_minimum = df_healthy_wobble[healthy_meets_minimum_mask].copy()

    usable_hit_mask = np.abs(usable_wobble_minimum['drift_score'] -  usable_wobble_minimum['wobble_mean']) >= usable_wobble_minimum['wobble_std'] * threshold
    healthy_hit_mask = np.abs(healthy_wobble_minimum['drift_score'] -  healthy_wobble_minimum['wobble_mean']) >= healthy_wobble_minimum['wobble_std'] * threshold
    usable_wobble_minimum['hit'] = usable_hit_mask
    healthy_wobble_minimum['hit'] = healthy_hit_mask

    usable_row_size = len(usable_wobble_minimum)
    usable_hit_count = usable_wobble_minimum['hit'].sum()
    usable_nonhit_count = usable_row_size - usable_hit_count
    
    rng = np.random.default_rng(54321)
    p_values = []
    for _ in range(1000):
        draw = healthy_wobble_minimum.groupby('batter').sample(n=1, random_state=rng)
        healthy_row_size = len(draw)
        healthy_hit_count = draw['hit'].sum()
        healthy_nonhit_count = healthy_row_size - healthy_hit_count
        hitter_fisher_test = stats.fisher_exact([[usable_hit_count, usable_nonhit_count], [healthy_hit_count, healthy_nonhit_count]], alternative='greater')
        p_values.append(hitter_fisher_test.pvalue)
    p_values_array = np.array(p_values)
    p_values_dict = {'p_value_median': np.median(p_values_array),
                     'p_value_min': np.min(p_values_array),
                     'p_value_max': np.max(p_values_array),
                     'p_value_share': np.mean(p_values_array < 0.017)
                    }
    
    return usable_wobble_minimum, healthy_wobble_minimum, p_values_array, p_values_dict

def find_missing_transactions(batter_dict, transactions):
    txn_list = []

    df_transactions = pd.json_normalize(transactions)
    for batter, windows in batter_dict.items():
        for start_date, end_date in windows:
                txn_mask = (df_transactions['person.id'] == batter) & (pd.to_datetime(df_transactions['effectiveDate']).between(pd.Timestamp(start_date) - pd.Timedelta(days=3), pd.Timestamp(end_date) + pd.Timedelta(days=3))) 
                txn = df_transactions[txn_mask]
                txn_list.append(txn)
                
    df_txn = pd.concat(txn_list)
    df_txn['date'] = pd.to_datetime(df_txn['effectiveDate'])
    df_txn['person.id'] = df_txn['person.id'].astype(int)
    df_txn['description'] = df_txn['description'].str.lower()
    injure_mask = df_txn['description'].str.contains('injured list')
    injure_active = (df_txn['description'].str.contains('injured list')) & (df_txn['description'].str.contains('activated'))
    df_txn['type'] = np.select([injure_active, injure_mask], ['activated', 'placed'], default='other')
    df_txn['injury_type'] = np.select([injure_mask, injure_active], ['mechanical', 'mechanical'], default='needs review')
    
    df_txn['lead_time_category'] = 0
    df_txn['notes'] = 'none'
    df_txn['source'] = 'statsapi'
    df_txn['core_trunk'] = False
    
    df_txn = df_txn.rename(columns={'person.id': 'batter_id'})        
    df_txn_filtered = df_txn[['batter_id', 'type', 'date', 'description', 'injury_type', 'lead_time_category', 'notes', 'source', 'core_trunk']]
    
    #df = pd.concat(df, df_txn_filtered, Axis=0)
    


    return df_txn, df_txn_filtered

def get_transactions():
    url = statsapi.BASE_URL + "v1/transactions"
    response = requests.get(url, params={
        'startDate': '2026-03-26',
        'endDate': '2026-09-28'
    })
    response.status_code

    data = response.json()

    gap_url = 'https://statsapi.mlb.com/api/v1/schedule?sportId=1&gameType=R&startDate=2026-07-13&endDate=2026-07-16'
    gap_response = requests.get(gap_url
    )
    gap_response.status_code

    gap_data = gap_response.json()

    transactions = data['transactions']
    return transactions, gap_data
#len(transactions)