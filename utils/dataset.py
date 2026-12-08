import torch
from torch.utils.data import Dataset, DataLoader
import pickle
from typing import Dict, List, Optional, Tuple
import random
import numpy as np
from collections import defaultdict


class SingleSessionDataset(Dataset):
    """Dataset for a single session"""
    
    def __init__(self, session_data: Dict, session_name: str, time_bins: int = 64):
        super().__init__()
        
        self.session_name = session_name
        self.time_bins = time_bins
        
        # Parse session name: MonkeyName_TaskName_sessionData
        parts = session_name.split('_')
        self.monkey = parts[0]
        self.task = parts[1] if len(parts) > 1 else 'unknown'
        self.session_date = parts[2] if len(parts) > 2 else 'unknown'
        
        # Check required data fields
        if 'firing_rate' not in session_data or 'curs_p' not in session_data or 'curs_v' not in session_data:
            raise ValueError(f"Missing required data for session {session_name}")
        
        # Get trial lists
        self.firing_rate_trials = session_data['firing_rate']  # List of (n_neurons, T_trial)
        self.curs_p_trials = session_data['curs_p']            # List of (2, T_trial) 
        self.curs_v_trials = session_data['curs_v']            # List of (2, T_trial)
        
        # Get metadata
        self.meta = session_data.get('meta', {})
        
        # Filter valid trials (sufficient length)
        self.valid_trials = []
        for trial_idx in range(len(self.firing_rate_trials)):
            # Check if all data have consistent and sufficient length
            spike_length = self.firing_rate_trials[trial_idx].shape[1]
            pos_length = self.curs_p_trials[trial_idx].shape[1] 
            vel_length = self.curs_v_trials[trial_idx].shape[1]
            
            if spike_length == pos_length == vel_length and spike_length >= self.time_bins:
                self.valid_trials.append(trial_idx)
        
        # Store dimension info
        if len(self.valid_trials) > 0:
            self.num_neurons = self.firing_rate_trials[self.valid_trials[0]].shape[0]
            self.behavior_dim = 2  # position(2) + velocity(2)
        else:
            raise ValueError(f"No valid trials found in session {session_name}")
        
        self.total_trials = len(self.firing_rate_trials)
        self.num_valid_trials = len(self.valid_trials)
        
        print(f"Session {session_name}: {self.total_trials} total trials, "
              f"{self.num_valid_trials} valid trials (>= {time_bins} time bins), "
              f"neurons: {self.num_neurons}, behavior_dim: {self.behavior_dim}")
        
        if self.num_valid_trials == 0:
            raise ValueError(f"No valid trials found in session {session_name}")
    
    def __len__(self):
        return self.num_valid_trials
    
    def __getitem__(self, idx):
        # Get actual trial index
        trial_idx = self.valid_trials[idx]
        
        # Get trial data
        trial_spikes = self.firing_rate_trials[trial_idx]  # (n_neurons, T_trial)
        trial_pos = self.curs_p_trials[trial_idx]          # (2, T_trial)
        trial_vel = self.curs_v_trials[trial_idx]          # (2, T_trial)
        
        trial_length = trial_spikes.shape[1]
        
        # Randomly select a time window
        max_start_offset = trial_length - self.time_bins
        start_offset = np.random.randint(0, max_start_offset + 1)
        
        window_start = start_offset
        window_end = window_start + self.time_bins
        
        # Extract window data and transpose to [time, features]
        neural_window = trial_spikes[:, window_start:window_end].copy()  # [time_bins, num_neurons]
        # pos_window = trial_pos[:, window_start:window_end].copy()        # [time_bins, 2]
        vel_window = trial_vel[:, window_start:window_end].copy()        # [time_bins, 2]
        
        # Combine behavior data: position + velocity
        behavior_window = vel_window#np.concatenate([pos_window, vel_window], axis=1)  # [time_bins, 4]
        
        # Convert to tensors
        neural = torch.from_numpy(neural_window).float()
        behavior = torch.from_numpy(behavior_window).float()
        
        sample = {
            'neural': neural,                # [time_bins, num_neurons]
            'behavior': behavior,            # [time_bins, 2]  # position+velocity
            'session_name': self.session_name,
            'monkey': self.monkey,
            'trial_idx': trial_idx
        }
            
        return sample

class FlexibleSubjectSessionSplitter:
    """Flexible data splitter that can handle any combination of training and test subjects"""
    
    def __init__(self, all_data: Dict, train_subjects: List[str] = ['CHEWIE'], 
                 test_subjects: List[str] = ['MIHILI'], 
                 val_sessions_per_train_subject: int = 2,
                 val_sessions_per_test_subject: int = 0,
                 train_sessions_per_train_subject: Optional[int] = None):  # 新增参数
        """
        Flexible splitter that adapts to any subject configuration
        
        Args:
            train_sessions_per_train_subject: Number of training sessions per training subject.
                                            If None, uses all available sessions except validation ones.
                                            Min value: 1, Max value: total_sessions - val_sessions_per_train_subject
        """
        self.all_data = all_data
        self.train_subjects = [s.upper() for s in train_subjects]
        self.test_subjects = [s.upper() for s in test_subjects]
        self.val_sessions_per_train_subject = val_sessions_per_train_subject
        self.val_sessions_per_test_subject = val_sessions_per_test_subject
        self.train_sessions_per_train_subject = train_sessions_per_train_subject  # 新增
        
        # Parse session information
        self.session_info = self._parse_sessions()
        
        # Validate that specified subjects exist in data
        self._validate_subjects()
        
        # Validate train_sessions_per_train_subject parameter
        self._validate_train_session_count()  # 新增验证
        
        # Perform data splitting
        self.train_sessions, self.val_sessions, self.test_sessions = self._split_data()
        
        self._print_split_summary()
    
    def _validate_train_session_count(self):
        """Validate train_sessions_per_train_subject parameter"""
        if self.train_sessions_per_train_subject is None:
            return  # 使用默认行为
        
        # 检查每个训练被试的session数量
        for subject in self.train_subjects:
            if subject in self.session_info:
                total_sessions = len(self.session_info[subject])
                max_train_sessions = total_sessions - self.val_sessions_per_train_subject
                
                if self.train_sessions_per_train_subject < 1:
                    raise ValueError(f"train_sessions_per_train_subject must be at least 1, got {self.train_sessions_per_train_subject}")
                
                if self.train_sessions_per_train_subject > max_train_sessions:
                    raise ValueError(
                        f"train_sessions_per_train_subject ({self.train_sessions_per_train_subject}) "
                        f"exceeds maximum for subject {subject}: {max_train_sessions} "
                        f"(total: {total_sessions}, val: {self.val_sessions_per_train_subject})"
                    )
                
                print(f"Subject {subject}: will use {self.train_sessions_per_train_subject}/{max_train_sessions} available training sessions")
    
    def _parse_sessions(self) -> Dict:
        """Parse information for all sessions with improved date handling"""
        session_info = defaultdict(list)
        
        for session_name in self.all_data.keys():
            # Parse session name: Subject_Task_Date or Subject_Date
            parts = session_name.split('_')
            subject = parts[0].upper()
            
            # 更智能的日期提取
            date_str = None
            date_sort_key = 0
            
            # 查找8位数字的日期模式
            for part in parts[1:]:  # 跳过subject部分
                if len(part) == 8 and part.isdigit():
                    date_str = part
                    break
            
            # 如果没找到标准日期，尝试其他格式
            if date_str is None:
                # 尝试6位或其他格式
                for part in parts[1:]:
                    if part.isdigit() and len(part) >= 6:
                        date_str = part
                        break
            
            # 如果还是没找到，使用整个session名作为排序键
            if date_str is None:
                date_str = session_name
                date_sort_key = hash(session_name)  # 使用hash作为排序键
                print(f"Warning: No date found in session {session_name}, using hash for sorting")
            else:
                try:
                    date_sort_key = int(date_str)
                except:
                    date_sort_key = hash(date_str)
                    print(f"Warning: Cannot parse date {date_str} in session {session_name}")
            
            session_info[subject].append({
                'session_name': session_name,
                'subject': subject,
                'date_str': date_str,
                'date_sort_key': date_sort_key,
                'parts': parts
            })
        
        # Sort sessions by date for each subject and print sorting info
        for subject in session_info:
            print(f"\nSorting sessions for subject {subject}:")
            print("Before sorting:")
            for s in session_info[subject]:
                print(f"  {s['session_name']} -> date_key: {s['date_sort_key']}")
            
            session_info[subject].sort(key=lambda x: x['date_sort_key'])
            
            print("After sorting (chronological order):")
            for i, s in enumerate(session_info[subject]):
                print(f"  {i+1}. {s['session_name']} -> date_key: {s['date_sort_key']}")
        
        return dict(session_info)
    
    def _split_data(self) -> Tuple[List[str], List[str], List[str]]:
        """Perform data splitting with improved logging and train session count control"""
        train_sessions = []
        val_sessions = []
        test_sessions = []
        
        for subject in self.session_info.keys():
            sessions = self.session_info[subject]
            print(f"\nProcessing subject {subject} ({len(sessions)} sessions):")
            
            # 显示所有sessions的顺序
            print("  Sessions in chronological order:")
            for i, session in enumerate(sessions):
                print(f"    {i+1}. {session['session_name']} (date: {session['date_str']})")
            
            if subject in self.test_subjects:
                # Test subjects - 所有sessions都用于测试
                test_sessions.extend([s['session_name'] for s in sessions])
                print(f"  → All {len(sessions)} sessions assigned to TEST SET (cross-subject)")
                    
            elif subject in self.train_subjects:
                # Training subjects - 按时间划分，并支持训练session数量控制
                if len(sessions) <= self.val_sessions_per_train_subject:
                    # If insufficient sessions, use all for training
                    train_sessions.extend([s['session_name'] for s in sessions])
                    print(f"  → All {len(sessions)} sessions assigned to TRAIN SET (insufficient for validation)")
                else:
                    # 计算可用于训练的session数量
                    max_train_sessions = len(sessions) - self.val_sessions_per_train_subject
                    
                    # 确定实际使用的训练session数量
                    if self.train_sessions_per_train_subject is None:
                        # 默认行为：使用所有可用的训练sessions
                        actual_train_sessions = max_train_sessions
                    else:
                        # 使用指定的训练session数量
                        actual_train_sessions = min(self.train_sessions_per_train_subject, max_train_sessions)
                    
                    # 计算分割点
                    train_end = actual_train_sessions  # 从最早的session开始取
                    val_start = len(sessions) - self.val_sessions_per_train_subject  # 验证集仍然取最晚的sessions
                    
                    # 分配sessions
                    train_part = sessions[:train_end]  # 最早的N个sessions用于训练
                    val_part = sessions[val_start:]    # 最晚的M个sessions用于验证
                    
                    train_sessions.extend([s['session_name'] for s in train_part])
                    val_sessions.extend([s['session_name'] for s in val_part])
                    
                    print(f"  → First {actual_train_sessions} sessions assigned to TRAIN SET:")
                    for s in train_part:
                        print(f"      {s['session_name']} (date: {s['date_str']})")
                    
                    if actual_train_sessions < max_train_sessions:
                        skipped_count = max_train_sessions - actual_train_sessions
                        skipped_sessions = sessions[train_end:val_start]
                        print(f"  → {skipped_count} middle sessions SKIPPED (not used in training or validation):")
                        for s in skipped_sessions:
                            print(f"      {s['session_name']} (date: {s['date_str']}) - SKIPPED")
                    
                    print(f"  → Last {self.val_sessions_per_train_subject} sessions assigned to VALIDATION SET:")
                    for s in val_part:
                        print(f"      {s['session_name']} (date: {s['date_str']})")
            else:
                # Subjects not in train or test lists - skip
                print(f"  → Skipping subject {subject} (not in train or test lists)")
        
        return train_sessions, val_sessions, test_sessions
    
    def _validate_subjects(self):
        """Validate that specified subjects exist in the data"""
        available_subjects = set(self.session_info.keys())
        requested_train = set(self.train_subjects)
        requested_test = set(self.test_subjects)
        
        # Check if train subjects exist
        missing_train = requested_train - available_subjects
        if missing_train:
            print(f"WARNING: Requested training subjects not found in data: {missing_train}")
            print(f"Available subjects: {sorted(available_subjects)}")
            # Remove missing subjects
            self.train_subjects = [s for s in self.train_subjects if s in available_subjects]
        
        # Check if test subjects exist
        missing_test = requested_test - available_subjects
        if missing_test:
            print(f"WARNING: Requested test subjects not found in data: {missing_test}")
            print(f"Available subjects: {sorted(available_subjects)}")
            # Remove missing subjects
            self.test_subjects = [s for s in self.test_subjects if s in available_subjects]
        
        # Check for overlapping subjects
        overlap = requested_train & requested_test
        if overlap:
            print(f"WARNING: Subjects appear in both train and test lists: {overlap}")
            print("These subjects will be used for testing only.")
            # Remove from train list
            self.train_subjects = [s for s in self.train_subjects if s not in overlap]
        
        # Final validation
        if not self.train_subjects and not self.test_subjects:
            raise ValueError("No valid training or test subjects found!")
        
        print(f"Final configuration:")
        print(f"  Training subjects: {self.train_subjects}")
        print(f"  Test subjects: {self.test_subjects}")
        print(f"  Train sessions per training subject: {self.train_sessions_per_train_subject if self.train_sessions_per_train_subject is not None else 'all available'}")
    
    def _print_split_summary(self):
        """Print splitting summary with dates and training session info"""
        print(f"\n{'='*80}")
        print(f"FLEXIBLE DATA SPLIT SUMMARY WITH DATES:")
        print(f"{'='*80}")
        print(f"Train set: {len(self.train_sessions)} sessions")
        print(f"Validation set: {len(self.val_sessions)} sessions") 
        print(f"Test set: {len(self.test_sessions)} sessions")
        
        # 新增：显示训练session控制信息
        if self.train_sessions_per_train_subject is not None:
            print(f"Training sessions per subject: {self.train_sessions_per_train_subject} (limited)")
        else:
            print(f"Training sessions per subject: all available (default)")
        
        print(f"{'='*80}")
        
        # 显示每个集合的详细信息，包括日期
        for split_name, sessions in [('TRAIN SET', self.train_sessions), 
                                   ('VALIDATION SET', self.val_sessions), 
                                   ('TEST SET', self.test_sessions)]:
            if sessions:
                print(f"\n{split_name} details (with dates):")
                
                # 按被试分组显示
                subject_sessions = defaultdict(list)
                for session in sessions:
                    subject = session.split('_')[0].upper()
                    # 从session_info中找到对应的日期信息
                    for subj, sess_list in self.session_info.items():
                        if subj == subject:
                            for sess_info in sess_list:
                                if sess_info['session_name'] == session:
                                    subject_sessions[subject].append(sess_info)
                                    break
                
                for subject, sess_list in sorted(subject_sessions.items()):
                    subject_type = ""
                    if subject in self.train_subjects:
                        subject_type = "(training subject)"
                    elif subject in self.test_subjects:
                        subject_type = "(test subject)"
                    
                    print(f"  {subject}: {len(sess_list)} sessions {subject_type}")
                    for sess_info in sess_list:
                        print(f"    - {sess_info['session_name']} (date: {sess_info['date_str']})")
        
        print(f"\n{'='*80}")
    
    def get_data_splits(self) -> Tuple[Dict, Dict, Dict]:
        """Get split data"""
        train_data = {s: self.all_data[s] for s in self.train_sessions if s in self.all_data}
        val_data = {s: self.all_data[s] for s in self.val_sessions if s in self.all_data}
        test_data = {s: self.all_data[s] for s in self.test_sessions if s in self.all_data}
        
        return train_data, val_data, test_data

class MultiSessionDataLoader:
    """Multi-session data loader with train/validation/test splits support"""
    
    def __init__(self, data_dict: Dict, time_bins: int = 64, batch_size: int = 32, 
                 shuffle: bool = True, drop_last: bool = False):
        """
        Args:
            data_dict: Session data dictionary {session_name: session_data}
            time_bins: Time window size
            batch_size: Batch size
            shuffle: Whether to shuffle
            drop_last: Whether to drop last incomplete batch
        """
        self.data_dict = data_dict
        self.time_bins = time_bins
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        
        # Create datasets
        self.datasets = {}
        self.dataloaders = {}
        
        for session_name, session_data in data_dict.items():
            try:
                dataset = SingleSessionDataset(session_data, session_name, time_bins)
                dataloader = DataLoader(
                    dataset, 
                    batch_size=batch_size,
                    shuffle=shuffle,
                    drop_last=drop_last
                )
                
                self.datasets[session_name] = dataset
                self.dataloaders[session_name] = dataloader
                
            except ValueError as e:
                print(f"Skipping session {session_name}: {e}")
        
        if not self.dataloaders:
            raise ValueError("No valid sessions found!")
        
        self.session_names = list(self.dataloaders.keys())
        
        # Calculate total iteration count
        self.total_batches = sum(len(loader) for loader in self.dataloaders.values())
        
        # Print summary
        self._print_summary()
    
    def _print_summary(self):
        """Print data summary"""
        print(f"\nMultiSessionDataLoader Summary:")
        print(f"Sessions: {len(self.session_names)}")
        print(f"Total batches: {self.total_batches}")
        
        total_trials = sum(len(dataset) for dataset in self.datasets.values())
        print(f"Total trials: {total_trials}")
        
        # Statistics by subject
        subject_stats = defaultdict(lambda: {'sessions': 0, 'trials': 0})
        for session_name, dataset in self.datasets.items():
            subject = session_name.split('_')[0].upper()
            subject_stats[subject]['sessions'] += 1
            subject_stats[subject]['trials'] += len(dataset)
        
        print("Statistics by subject:")
        for subject, stats in subject_stats.items():
            print(f"  {subject}: {stats['sessions']} sessions, {stats['trials']} trials")
    
    def __iter__(self):
        """Iterate through all data"""
        all_batches = []
        
        # Collect all batches
        for session_name, dataloader in self.dataloaders.items():
            for batch in dataloader:
                all_batches.append((session_name, batch))
        
        # Shuffle order if needed
        if self.shuffle:
            random.shuffle(all_batches)
        
        # Return batches
        for session_name, batch in all_batches:
            yield session_name, batch
    
    def __len__(self):
        return self.total_batches


def create_data_splits(pkl_file: str, train_subjects: List[str] = ['CHEWIE'],
                      test_subjects: List[str] = ['MIHILI'], 
                      val_sessions_per_train_subject: int = 2,
                      val_sessions_per_test_subject: int = 0,
                      train_sessions_per_train_subject: Optional[int] = None):  # 新增参数
    """
    Create flexible train/validation/test data splits that can work with any subject configuration
    
    Args:
        pkl_file: Data file path
        train_subjects: List of training subjects (can be any subjects present in data)
        test_subjects: List of testing subjects (can be any subjects present in data)
        val_sessions_per_train_subject: Number of recent sessions per TRAINING subject for validation
        val_sessions_per_test_subject: Number of recent sessions per TEST subject for validation (usually 0)
        train_sessions_per_train_subject: Number of training sessions per training subject. 
                                        If None, uses all available sessions except validation ones.
                                        Min: 1, Max: total_sessions - val_sessions_per_train_subject
    
    Returns:
        Tuple[Dict, Dict, Dict]: (train_data, val_data, test_data)
        - train_data: Training sessions from train_subjects (earliest sessions)
        - val_data: Validation sessions from train_subjects (recent sessions) + test_subjects (if specified)
        - test_data: Test sessions from test_subjects (most/all sessions)
    """
    # Load all data
    print(f"Loading data from {pkl_file}...")
    with open(pkl_file, 'rb') as f:
        all_data = pickle.load(f)
    
    print(f"Loaded {len(all_data)} sessions total")
    
    # Show available subjects before splitting
    available_subjects = set()
    for session_name in all_data.keys():
        subject = session_name.split('_')[0].upper()
        available_subjects.add(subject)
    
    print(f"Available subjects in data: {sorted(available_subjects)}")
    
    # Create flexible splitter
    splitter = FlexibleSubjectSessionSplitter(
        all_data=all_data,
        train_subjects=train_subjects,
        test_subjects=test_subjects,
        val_sessions_per_train_subject=val_sessions_per_train_subject,
        val_sessions_per_test_subject=val_sessions_per_test_subject,
        train_sessions_per_train_subject=train_sessions_per_train_subject  # 新增
    )
    
    # Get split data
    train_data, val_data, test_data = splitter.get_data_splits()
    
    # Print clear explanation of the splits (更新说明)
    print(f"\n{'='*80}")
    print(f"FLEXIBLE DATA SPLIT EXPLANATION:")
    print(f"{'='*80}")
    print(f"CONFIGURATION:")
    print(f"  Requested training subjects: {train_subjects}")
    print(f"  Requested test subjects: {test_subjects}")
    print(f"  Validation sessions per training subject: {val_sessions_per_train_subject}")
    print(f"  Training sessions per training subject: {train_sessions_per_train_subject if train_sessions_per_train_subject is not None else 'all available'}")
    print(f"  Validation sessions per test subject: {val_sessions_per_test_subject}")
    print(f"")
    print(f"RESULTING SPLITS:")
    print(f"TRAIN SET ({len(train_data)} sessions):")
    if train_sessions_per_train_subject is not None:
        print(f"  - First {train_sessions_per_train_subject} sessions from each training subject: {splitter.train_subjects}")
    else:
        print(f"  - Early sessions from training subjects: {splitter.train_subjects}")
    print(f"  - Used for model training")
    print(f"")
    print(f"VALIDATION SET ({len(val_data)} sessions):")
    if val_sessions_per_train_subject > 0:
        print(f"  - Last {val_sessions_per_train_subject} sessions from each training subject: {splitter.train_subjects}")
        print(f"  - Tests WITHIN-SUBJECT generalization")
    if val_sessions_per_test_subject > 0:
        print(f"  - Last {val_sessions_per_test_subject} sessions from each test subject: {splitter.test_subjects}")
    print(f"  - Used for model selection and hyperparameter tuning")
    print(f"")
    print(f"TEST SET ({len(test_data)} sessions):")
    print(f"  - Sessions from test subjects: {splitter.test_subjects}")
    print(f"  - Tests CROSS-SUBJECT generalization")
    print(f"  - Used for final model evaluation")
    print(f"{'='*80}")
    
    return train_data, val_data, test_data

