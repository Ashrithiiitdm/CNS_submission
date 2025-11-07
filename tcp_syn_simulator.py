# tcp_syn_simulator.py
import pandas as pd
import numpy as np
import joblib
import warnings
from datetime import datetime
import random

warnings.filterwarnings('ignore')

class TCPSYNTrafficSimulator:
    """
    Simulates real-time TCP SYN traffic by generating synthetic packets
    based on statistical properties of normal and SYN attack patterns.
    """
    
    def __init__(self, artifacts_path='pipeline_artifacts.pkl'):
        print("Initializing TCP-SYN Traffic Simulator...")
        
        # Load artifacts to get feature information
        try:
            self.artifacts = joblib.load(artifacts_path)
            self.feature_order = self.artifacts['feature_order']
            self.input_dim = self.artifacts['input_dim']
            self.timesteps = self.artifacts['timesteps']
            print(f"Loaded artifacts with {len(self.feature_order)} features")
        except Exception as e:
            print(f"Error loading artifacts: {e}")
            self.artifacts = None
            return
            
        # Load training data to get statistical patterns
        try:
            self.train_df = pd.read_parquet("./Syn-training.parquet")
            self.test_df = pd.read_parquet("./Syn-testing.parquet")
            
            # Convert labels to binary (1 for SYN attacks, 0 for normal)
            self.train_df["Label"] = self.train_df["Label"].apply(
                lambda x: 1 if "syn" in str(x).lower() else 0
            )
            self.test_df["Label"] = self.test_df["Label"].apply(
                lambda x: 1 if "syn" in str(x).lower() else 0
            )
            
            # Separate normal and attack patterns
            self.normal_samples = self.train_df[self.train_df["Label"] == 0]
            self.attack_samples = self.train_df[self.train_df["Label"] == 1]
            
            print(f"Loaded {len(self.normal_samples)} normal and {len(self.attack_samples)} SYN attack patterns")
            
            # Calculate feature statistics for synthetic generation
            self._calculate_feature_stats()
            
        except Exception as e:
            print(f"Error loading training data: {e}")
            self.normal_samples = None
            self.attack_samples = None
            return
    
    def _calculate_feature_stats(self):
        """Calculate mean and std for each feature for synthetic data generation"""
        self.normal_stats = {}
        self.attack_stats = {}
        
        for feature in self.feature_order:
            if feature in self.normal_samples.columns:
                self.normal_stats[feature] = {
                    'mean': self.normal_samples[feature].mean(),
                    'std': self.normal_samples[feature].std(),
                    'min': self.normal_samples[feature].min(),
                    'max': self.normal_samples[feature].max()
                }
                
            if feature in self.attack_samples.columns:
                self.attack_stats[feature] = {
                    'mean': self.attack_samples[feature].mean(),
                    'std': self.attack_samples[feature].std(),
                    'min': self.attack_samples[feature].min(),
                    'max': self.attack_samples[feature].max()
                }
    
    def _generate_synthetic_packet(self, is_attack=False, noise_factor=0.25):
        """Generate a synthetic network packet based on learned patterns"""
        
        stats = self.attack_stats if is_attack else self.normal_stats
        base_samples = self.attack_samples if is_attack else self.normal_samples
        
        # Start with a random base sample
        base_idx = np.random.randint(0, len(base_samples))
        base_packet = base_samples.iloc[base_idx].copy()
        
        # Add controlled noise to make it synthetic
        synthetic_packet = base_packet.copy()
        
        for feature in self.feature_order:
            if feature in stats:
                # Add gaussian noise scaled by feature's std
                std = stats[feature]['std']
                if pd.isna(std) or std == 0:
                    continue
                    
                # Increase noise for more challenging detection
                noise = np.random.normal(0, std * noise_factor)
                
                # Add occasional adversarial noise spikes for attacks
                if is_attack and np.random.random() < 0.15:  # 15% chance of adversarial noise
                    adversarial_noise = np.random.normal(0, std * 0.5)  # Higher noise
                    noise += adversarial_noise
                
                synthetic_packet[feature] = base_packet[feature] + noise
                
                # Ensure realistic bounds but allow some boundary violations for challenging cases
                min_val = stats[feature]['min']
                max_val = stats[feature]['max']
                
                # Allow 5% of values to slightly exceed bounds for realism
                if np.random.random() < 0.95:
                    synthetic_packet[feature] = np.clip(synthetic_packet[feature], min_val, max_val)
                
                # Ensure non-negative for certain features
                if any(keyword in feature.lower() for keyword in 
                       ['length', 'size', 'count', 'duration', 'time']):
                    synthetic_packet[feature] = max(0, synthetic_packet[feature])
        
        # Set the correct label
        synthetic_packet['Label'] = 1 if is_attack else 0
        
        return synthetic_packet
    
    def get_next_packet(self, attack_probability=0.2):
        """
        Generate the next packet in the simulation with varying attack difficulty
        
        Args:
            attack_probability: Probability of generating a SYN attack packet
            
        Returns:
            pd.DataFrame: Single row dataframe with the packet
            str: Attack type ("Normal" or "SYN Attack")
        """
        
        if self.normal_samples is None or self.attack_samples is None:
            return None, None
            
        # Decide if this packet is an attack
        is_attack = np.random.random() < attack_probability
        
        if is_attack:
            # Choose attack type with varying difficulty
            attack_type_roll = np.random.random()
            
            if attack_type_roll < 0.4:  # 40% - Basic synthetic attacks
                packet = self._generate_synthetic_packet(is_attack=True, noise_factor=0.3)
                packet_df = packet.to_frame().T
                attack_type = "SYN Attack"
            elif attack_type_roll < 0.7:  # 30% - Enhanced realistic attacks  
                packet_df, attack_type = self.generate_realistic_syn_attack()
            else:  # 30% - Stealthy attacks (hardest to detect)
                packet_df, attack_type = self.generate_stealthy_syn_attack()
        else:
            # Generate normal packet with higher noise to increase false positive challenges
            packet = self._generate_synthetic_packet(is_attack=False, noise_factor=0.2)
            packet_df = packet.to_frame().T
            attack_type = "Normal"
        
        return packet_df, attack_type
    
    def generate_realistic_syn_attack(self):
        """Generate a realistic SYN flood attack packet with typical characteristics"""
        
        # Start with a random attack sample
        base_idx = np.random.randint(0, len(self.attack_samples))
        attack_packet = self.attack_samples.iloc[base_idx].copy()
        
        # Enhance SYN flood characteristics
        # SYN floods typically have:
        # - High packet rates
        # - Small packet sizes
        # - Many connection attempts
        # - Short durations per connection
        
        # Modify specific features to make it more SYN-flood like
        modifications = {
            'Flow Duration': np.random.uniform(0, 100),  # Very short flows
            'Total Fwd Packets': np.random.randint(1, 3),  # Few forward packets
            'Total Backward Packets': 0,  # No response packets
            'Flow Bytes/s': np.random.uniform(1000, 50000),  # High bytes per second
            'Flow Packets/s': np.random.uniform(100, 1000),  # High packet rate
        }
        
        for feature, value in modifications.items():
            if feature in attack_packet.index:
                attack_packet[feature] = value
        
        attack_packet['Label'] = 1
        
        return attack_packet.to_frame().T, "Enhanced SYN Attack"
    
    def generate_stealthy_syn_attack(self):
        """Generate a stealthy SYN attack that mimics normal traffic patterns"""
        
        # Start with a normal packet but modify it to be a subtle attack
        normal_idx = np.random.randint(0, len(self.normal_samples))
        stealthy_packet = self.normal_samples.iloc[normal_idx].copy()
        
        # Apply subtle attack characteristics that are harder to detect
        # Mix normal patterns with slight attack indicators
        attack_idx = np.random.randint(0, len(self.attack_samples))
        attack_sample = self.attack_samples.iloc[attack_idx]
        
        # Blend features (70% normal, 30% attack characteristics)
        blend_ratio = 0.3
        for feature in self.feature_order:
            if feature in stealthy_packet.index and feature in attack_sample.index:
                if not pd.isna(attack_sample[feature]) and not pd.isna(stealthy_packet[feature]):
                    stealthy_packet[feature] = (
                        (1 - blend_ratio) * stealthy_packet[feature] + 
                        blend_ratio * attack_sample[feature]
                    )
        
        # Add subtle noise to make it more challenging
        for feature in self.feature_order:
            if feature in stealthy_packet.index:
                noise = np.random.normal(0, abs(stealthy_packet[feature]) * 0.1)
                stealthy_packet[feature] += noise
        
        stealthy_packet['Label'] = 1  # It's still an attack
        
        return stealthy_packet.to_frame().T, "Stealthy SYN Attack"

    def get_batch_packets(self, batch_size=10, attack_probability=0.3):
        """Generate a batch of packets for testing"""
        
        packets = []
        labels = []
        
        for _ in range(batch_size):
            packet_df, attack_type = self.get_next_packet(attack_probability)
            if packet_df is not None:
                packets.append(packet_df)
                labels.append(attack_type)
        
        if packets:
            batch_df = pd.concat(packets, ignore_index=True)
            return batch_df, labels
        
        return None, None

if __name__ == "__main__":
    # Test the simulator
    simulator = TCPSYNTrafficSimulator()
    
    print("\n" + "="*60)
    print("TESTING TCP-SYN SIMULATOR")
    print("="*60)
    
    for i in range(5):
        packet_df, attack_type = simulator.get_next_packet(attack_probability=0.4)
        if packet_df is not None:
            print(f"\nPacket {i+1}: {attack_type}")
            print(f"Features: {list(packet_df.columns[:5])}...")
            print(f"Label: {packet_df['Label'].iloc[0]}")
        else:
            print(f"Failed to generate packet {i+1}")