from __future__ import annotations
import argparse, random, os, collections
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
ACTIONS = ["L45", "L22", "FW", "R22", "R45"]
class QNet(nn.Module):
    def __init__(self, in_dim: int = 54, n_actions: int = 5):
       # in_dim=54 because stacking 3 observations of 18 sensors gives 54
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.value_stream= nn.Linear(64, 1) # value stream
        self.adv_stream= nn.Linear(64,n_actions) # advantage stream
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.feature(x)
        val = self.value_stream(f)
        adv = self.adv_stream(f)
        return val + adv - adv.mean(dim=1, keepdim=True)  #combining value and advantage into final Q-values
Transition = collections.namedtuple(
    "Transition", ["state", "action", "reward", "next_state", "done"]
)
class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        #deque drops the oldest memory when full
        self.buf: collections.deque = collections.deque(maxlen=capacity)
    def push(self, *args):
        #storing an experience in memory
        self.buf.append(Transition(*args))
    def sample(self, batch_size: int):
      # randomly picking a batch of past experiences
        batch = random.sample(self.buf, batch_size)
        return Transition(*zip(*batch))
    def __len__(self):
        return len(self.buf) #buffer length
def import_obelix(path: str):
    import importlib.util
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX

def shape_reward(raw_r: float, obs: np.ndarray, action: int,
                 prev_obs: np.ndarray | None) -> float:
    #clipping the raw reward to avoid large penalty
    r = float(np.clip(raw_r, -5.0, 2100.0))

    far  = obs[0:16:2]
    near = obs[1:16:2]
    ls = near[0]+near[1]+near[2]+far[0]+far[1]+far[2] #left sensor
    rs = near[5]+near[6]+near[7]+far[5]+far[6]+far[7] #right sensor
    fs = near[3]+near[4]+ far[3]+far[4] # front sensor
    sensor_sum = ls+rs+fs # total reading across all sensors
    ir = obs[16] #infrared sensor
    stuck = obs[17] # stuck sensor
    if stuck: # promoting turning when stuck
        if action in (0, 1, 3, 4):
            r += 1.0
        else:
            r -= 1.0
        return r
    if sensor_sum == 0: # if no sensor promoting exploration
        if action == 2:
            r += 0.1
        return r
    if action == 2: # in general FW promoted since the agent was learning to only rotate
        r += 0.5
    if action == 2 and fs > 0: # if fs>0 means forward sensor >0 so FW preferred]
        r += 0.5
    if ir == 1 and action == 2: #same with IR (means very near so stronger return)
        r += 1.0
    if fs > 0 and action in (0, 1, 3, 4): # discouraging turning when fs>0 and it turns
        r -= 0.3
    return r
    # I tried to make sure that agent atleast learns about forward sensor
    # reward shaping was removed for left and right sensor since it perfomed very bad on the wall case (repeatedly going in the wall and not able to escape)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obelix_py",type=str, required=True)
    ap.add_argument("--out",type=str, default="ddqn_weights.pth")
    ap.add_argument("--episodes",type=int, default=500)
    ap.add_argument("--max_steps",type=int, default=1000)
    ap.add_argument("--difficulty",type=int, default=2)
    ap.add_argument("--wall_obstacles", action="store_true")
    ap.add_argument("--box_speed",type=int, default=2)
    ap.add_argument("--scaling_factor",type=int,default=5)
    ap.add_argument("--arena_size", type=int, default=500)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--buf_cap", type=int, default=10_000)
    ap.add_argument("--target_update",type=int, default=200)
    ap.add_argument("--eps_start", type=float,default=1.0)
    ap.add_argument("--eps_end", type=float, default=0.05)
    ap.add_argument("--eps_decay", type=int, default=350_000)
    ap.add_argument("--warmup", type=int, default=800)
    ap.add_argument("--train_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    OBELIX = import_obelix(args.obelix_py)
    online_net=QNet()
    target_net=QNet()
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()
    optimizer = optim.Adam(online_net.parameters(), lr=args.lr)
    replay = ReplayBuffer(args.buf_cap)
    total_steps = 0
    eps = args.eps_start
    best_ep_r = -float("inf") # tracking the best episode reward seen
    for ep in range(args.episodes):
        env = OBELIX(
            scaling_factor  = args.scaling_factor,
            arena_size = args.arena_size,
            max_steps = args.max_steps,
            wall_obstacles = args.wall_obstacles,
            difficulty = args.difficulty,
            box_speed = args.box_speed,
            seed = args.seed + ep,
        )
        raw_s = env.reset()
        state = np.concatenate([raw_s, raw_s, raw_s])
        ep_r = 0.0
        prev_obs = None
        for _ in range(env.max_steps):
           #during warmup or with probability epsilon picking a random action
            if total_steps < args.warmup or random.random() < eps:
                action = random.randint(0, 4)
            else:
                with torch.no_grad():
                   #asking the network which action has the highest Q-value
                    st = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                    action = online_net(st).argmax(dim=1).item()
            raw_s2, raw_r, done = env.step(ACTIONS[action], render=False)
            r = shape_reward(raw_r, raw_s2, action, prev_obs)
            #this is used to maintain a 3-frame history for the network
            next_state = np.concatenate([state[18:], raw_s2])
            replay.push(
                state.astype(np.float32),
                action,
                float(r),
                next_state.astype(np.float32),
                float(done),
            )
            state = next_state
            prev_obs = raw_s2
            ep_r += r
            total_steps += 1
            eps = args.eps_end + (args.eps_start - args.eps_end) * \
                  max(0.0, 1.0 - total_steps / args.eps_decay)
            if len(replay) >= args.warmup and total_steps % args.train_every == 0:
                _train_step(online_net, target_net, optimizer,
                            replay, args.batch_size, args.gamma)
            #to periodically copy online network weights into the target network
            if total_steps % args.target_update == 0:
                target_net.load_state_dict(online_net.state_dict())
            if done:
                break
        if ep % 25 == 0:
            print(f"Ep {ep:4d} | steps={total_steps:7d} | eps={eps:.3f} "
                  f"| ep_r={ep_r:.1f}")
        #this means keep the best-performing weights, not just the final ones
        if ep_r > best_ep_r:
            best_ep_r = ep_r
            torch.save(online_net.state_dict(), args.out.replace(".pth", "_best.pth"))

    torch.save(online_net.state_dict(), args.out)
    print(f"\nSaved final weights → {args.out}")
    print(f"Saved best  weights → {args.out.replace('.pth', '_best.pth')}")
def _train_step(online: QNet, target: QNet, opt: optim.Optimizer,
                buf: ReplayBuffer, batch_size: int, gamma: float):
    batch = buf.sample(batch_size)
    states = torch.tensor(np.array(batch.state), dtype=torch.float32)
    actions = torch.tensor(batch.action, dtype=torch.long).unsqueeze(1)
    rewards = torch.tensor(batch.reward, dtype=torch.float32).unsqueeze(1)
    next_states = torch.tensor(np.array(batch.next_state), dtype=torch.float32)
    dones = torch.tensor(batch.done, dtype=torch.float32).unsqueeze(1)
    q_values = online(states).gather(1, actions)
    # computing target
    with torch.no_grad():
        next_actions = online(next_states).argmax(dim=1, keepdim=True)
        next_q = target(next_states).gather(1, next_actions)
        targets = rewards + gamma * next_q * (1.0 - dones)
    loss = nn.functional.smooth_l1_loss(q_values, targets)
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), 10.0) #Huber loss
    opt.step()
if __name__ == "__main__":
    main()