import torch
import torch.nn as nn
import torch.optim as optim
import gym
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt

# ====================== 经验回放缓冲区 ======================
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (
            torch.FloatTensor(state),
            torch.LongTensor(action).unsqueeze(1),
            torch.FloatTensor(reward).unsqueeze(1),
            torch.FloatTensor(next_state),
            torch.FloatTensor(done).unsqueeze(1)
        )
    
    def __len__(self):
        return len(self.buffer)

# ====================== DQN 网络结构 ======================
class DQNNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(DQNNetwork, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, x):
        return self.layers(x)

# ====================== DQN 智能体 ======================
class DQNAgent:
    def __init__(self, state_dim, action_dim, device):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        # 网络参数
        self.hidden_dim = 64
        self.gamma = 0.99  # 折扣因子
        self.lr = 1e-3     # 学习率
        self.epsilon = 1.0 # 初始探索率
        self.epsilon_min = 0.01 # 最小探索率
        self.epsilon_decay = 0.995 # 探索率衰减
        self.tau = 0.005   # 软更新系数
        
        # 创建当前网络和目标网络
        self.policy_net = DQNNetwork(state_dim, action_dim, self.hidden_dim).to(device)
        self.target_net = DQNNetwork(state_dim, action_dim, self.hidden_dim).to(device)
        
        # 初始化目标网络（硬更新）
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # 优化器
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        
        # 损失函数
        self.loss_fn = nn.MSELoss()
    
    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state)
                return q_values.argmax().item()
    
    def update_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def hard_update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def soft_update_target(self):
        for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)
    
    def update(self, replay_buffer, batch_size):
        if len(replay_buffer) < batch_size:
            return None
        
        state_batch, action_batch, reward_batch, next_state_batch, done_batch = replay_buffer.sample(batch_size)
        state_batch = state_batch.to(self.device)
        action_batch = action_batch.to(self.device)
        reward_batch = reward_batch.to(self.device)
        next_state_batch = next_state_batch.to(self.device)
        done_batch = done_batch.to(self.device)
        
        current_q_values = self.policy_net(state_batch).gather(1, action_batch)
        
        with torch.no_grad():
            next_q_values = self.target_net(next_state_batch).max(1)[0].unsqueeze(1)
            target_q_values = reward_batch + self.gamma * next_q_values * (1 - done_batch)
        
        loss = self.loss_fn(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.soft_update_target()
        
        return loss.item()

# ====================== 训练函数 ======================
def train():
    device = torch.device("cpu")
    env = gym.make("CartPole-v1")
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(state_dim, action_dim, device)
    replay_buffer = ReplayBuffer(capacity=100000)
    
    batch_size = 64
    max_episodes = 500
    target_reward = 200
    consecutive_success = 0
    required_success = 10
    
    episode_rewards = []
    episode_losses = []
    
    print("=" * 60)
    print("开始训练 DQN 于 CartPole-v1 环境")
    print(f"设备: {device}, 批次大小: {batch_size}, 最大回合数: {max_episodes}")
    print("=" * 60)
    
    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0
        episode_loss = 0
        steps = 0
        
        while True:
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            replay_buffer.push(state, action, reward, next_state, done)
            
            loss = agent.update(replay_buffer, batch_size)
            if loss is not None:
                episode_loss += loss
            
            state = next_state
            episode_reward += reward
            steps += 1
            
            if done:
                break
        
        agent.update_epsilon()
        
        episode_rewards.append(episode_reward)
        if steps > 0:
            episode_losses.append(episode_loss / steps)
        else:
            episode_losses.append(0)
        
        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
        
        print(f"回合: {episode + 1:3d} | 奖励: {episode_reward:3.0f} | 最近10回合平均: {avg_reward:5.1f} | 探索率: {agent.epsilon:.3f} | 步数: {steps}")
        
        if episode_reward >= target_reward:
            consecutive_success += 1
            if consecutive_success >= required_success:
                print(f"\n训练成功！连续 {required_success} 回合奖励达到 {target_reward}")
                break
        else:
            consecutive_success = 0
    
    env.close()
    print("\n训练完成！")
    
    return episode_rewards, episode_losses

# ====================== 结果分析函数 ======================
def analyze_results(rewards, losses):
    print("\n" + "=" * 60)
    print("训练结果分析")
    print("=" * 60)
    
    print(f"总回合数: {len(rewards)}")
    print(f"最大奖励: {max(rewards):.0f}")
    print(f"平均奖励: {np.mean(rewards):.2f}")
    print(f"最后10回合平均奖励: {np.mean(rewards[-10:]):.2f}")
    
    success_threshold = 195
    success_episodes = sum(1 for r in rewards if r >= success_threshold)
    success_rate = success_episodes / len(rewards) * 100
    print(f"成功率 (奖励 >= {success_threshold}): {success_rate:.1f}%")
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards, label='回合奖励')
    plt.plot(np.convolve(rewards, np.ones(10)/10, mode='valid'), label='10回合滑动平均', linewidth=2)
    plt.xlabel('回合')
    plt.ylabel('奖励')
    plt.title('回合奖励变化')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(losses, label='损失', color='orange', alpha=0.6)
    plt.plot(np.convolve(losses, np.ones(10)/10, mode='valid'), label='10回合滑动平均', color='red', linewidth=2)
    plt.xlabel('回合')
    plt.ylabel('损失')
    plt.title('训练损失变化')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
    print("\n结果图已保存为 training_results.png")

if __name__ == "__main__":
    rewards, losses = train()
    analyze_results(rewards, losses)
