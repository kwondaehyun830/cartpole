import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import matplotlib.pyplot as plt
import os

# 1. Q-Network
class DQN(nn.Module):
    # 이 모델은 상태를 받아 각 행동에대한 값(Q)를 출력함.
    def __init__(self, input_dim, output_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, output_dim)
        )
    def forward(self, x):
        #순전파에서는 입력상태에 대한 각 행동의 값을 동시에 계산함
        # 이 구조를 쓰게되면 모든행동의 Q값을 한번에 얻을 수 있기 때문에 효율적이다.
        return self.net(x)

# 2. Hyperparameters
GAMMA = 0.99 #미래의 보상에 주는 가중치. 1에 가까울수록 먼 미래 고려
LR = 0.001 #학습률 : 가중치의 갱신 크기, 너무 크면 발산하게되고 너무 작으면 수렴하게됨
BATCH_SIZE = 64 #한번 업데이트에 사용될 샘플의 수
MEM_SIZE = 10000 # 리플레이 버퍼의 용량, 작으면 안정성이 떨어지고 크면 초반 데이터가 금방 잊혀짐
SYNC_FREQ = 20 # 동기화주기, 네트워크 파라미터를 얼마나 자주 복사해올것인지 결정함
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = 500
NUM_EPISODES = 5000

# 상태차원의 개수와 행동 개수를 얻음
env = gym.make("CartPole-v1")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#정책 네트워크와 타깃 네트워크를 같은 구조로 만들고 타깃 네트워크는 주기마다 갱신하여 학습목표가 요동치는 것을 완화함
policy_net = DQN(state_dim, action_dim).to(device)
target_net = DQN(state_dim, action_dim).to(device)
target_net.load_state_dict(policy_net.state_dict())
optimizer = optim.Adam(policy_net.parameters(), lr=LR)
memory = deque(maxlen=MEM_SIZE) # 최근의 상호작용을 모아두고 샘플링하여 학습에 사용함. 이러면 데이터 사용효율을 높일수 있다.

def select_action(state, epsilon): # 엡실론 그리디 정책(확률대로 무작위 행동을 해서 새로운 상태를 탐험하고 나머진 현재 추정치가 높은 행동을 선택한다.)
    if random.random() < epsilon:
        return random.randrange(action_dim)
    state = torch.FloatTensor(state).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = policy_net(state)
    return q_values.argmax().item()

def train_step():
    # 배치를 학습하는 단계로, 충분한 표본이 쌓이기 전에는 업뎃을 하지않음
    if len(memory) < BATCH_SIZE: return
    batch = random.sample(memory, BATCH_SIZE)
    states, actions, rewards, dones, next_states = zip(*batch)
    # 텐서 변환(배치 연산을 하기 위해 모양을 맞춘다)
    states = torch.FloatTensor(np.array(states)).to(device)
    actions = torch.LongTensor(actions).unsqueeze(1).to(device)
    rewards = torch.FloatTensor(rewards).to(device)
    dones = torch.FloatTensor(dones).to(device)
    next_states = torch.FloatTensor(np.array(next_states)).to(device)
    #현재의 Q를 뽑아낸다
    curr_Q = policy_net(states).gather(1, actions).squeeze(1)
    #타깃 Q값을 만들고 다음 상태에서의 최대 Q값을 기준으로 목표치를 구성한다. 에피소드가 끝나면 미래보상을 안더함
    with torch.no_grad():
        next_Q = target_net(next_states).max(1)[0]
        target_Q = rewards + GAMMA * next_Q * (1 - dones)
    #DQN의 기본형태로 손실을 현재 추정치와 목표치의 제곱오차로 둔다.
    loss = nn.MSELoss()(curr_Q, target_Q)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

#학습 로그 저장용 리스트와 엡실론 초기값
reward_history = []
epsilon = EPS_START
solved = False

#메인 학습 루프(에피소드를 반복하여 정책을 개선)
for episode in range(NUM_EPISODES):
    #환경 초기화
    state, _ = env.reset()
    done = False
    total_reward = 0
    #하나의 에피소드 안에서 타임스탭 반복
    while not done:
        # 엡실론을 선형으로 감소
        # 초반에는 탐험을 넉넉히 하지만 점점 데이터를 활용해 성능을 끌어올린다.
        epsilon = max(EPS_END, EPS_START - episode / EPS_DECAY)
        # 행동을 선택하고 환경에 적용
        action = select_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        # 리플레이 버퍼에 저장
        memory.append((state, action, reward, done, next_state))
        # 상태를 다음으로 바꾸고 보상을 저장함
        state = next_state
        total_reward += reward
        # 한스텝 학습을 진행한다. 만약 버퍼가 충분히 채워지면 배치로 업데이트된다.
        train_step()
    # 일정 에피소드 마다 타깃 네트워크를 정책 네트워크로 동기화
    if episode % SYNC_FREQ == 0:
        target_net.load_state_dict(policy_net.state_dict())
    #로그를 기록하며 최근의 성과의 평균을 확인한다.
    reward_history.append(total_reward)
    mean10 = np.mean(reward_history[-10:])
    print(f"Ep {episode+1} | Reward: {total_reward} | Mean10: {mean10:.2f} | Epsilon: {epsilon:.3f}")
    # 최근 10개의 에피소드의 평균 보상이 기준을 넘으면 학습을 종료
    if mean10 >= 475.0 and episode+1 >= 10:
        print(f"\nSolved! {episode+1} episodes - Mean10={mean10:.2f}")
        solved = True
        break
#환경 정리
env.close()
#학습과정 시각화과정
# 각각의 에피소드 보상과 100단위의 에피소드 이동평균을 같이 그려서 추세를 볼수있게함
plt.figure(figsize=(12, 6))
plt.plot(reward_history, label='Episode Reward', color='skyblue', alpha=0.6)
plt.plot([np.mean(reward_history[max(0,i-99):i+1]) for i in range(len(reward_history))], label='Mean100', color='orange', linewidth=2)
plt.axhline(500, color='gray', linestyle='--', label='Goal (500)')
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('DQN CartPole-v1')
plt.legend()
plt.grid()
plt.show()

#영상저장
if solved:
    # 폴더 생성
    os.makedirs('./cartpole_videos', exist_ok=True)
    from gymnasium.wrappers import RecordVideo
    eval_env = gym.make("CartPole-v1", render_mode="rgb_array")
    eval_env = RecordVideo(eval_env, video_folder="./cartpole_videos", episode_trigger=lambda x: True)
    #평가시작
    state, _ = eval_env.reset()
    done = False
    total_reward = 0
    # 학습된 정책으로 행동을 선택
    while not done:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        with torch.no_grad():
            action = policy_net(state_tensor).argmax().item()
        next_state, reward, terminated, truncated, _ = eval_env.step(action)
        done = terminated or truncated
        state = next_state
        total_reward += reward
    eval_env.close()
    print(f"영상 저장 완료 (Reward: {total_reward})")
