
import csv
import json
import time
import numpy as np

from train_authors import train_trial



# CONFIGURATION


DATASET = 'Caco2_Wang'
DATA_NAME = 'caco2_wang'  # Folder inside authors_run/data/mine

TUNE_SEEDS = [1,2,3,4,5]

N_PARTICLES = 6
N_ITERS = 5  # Includes the initial swarm evaluation

W_START, W_END = 0.9, 0.4  # Inertia decreases over the run

C1 = C2 = 1.5

PSO_SEED = 0

N_DIMS = 3  # Number of hyperparameters being optimised

FAIL_SCORE = 10.0  # Failed trials receive a bad MAE score


# FILES


STAMP = time.strftime('%Y%m%d_%H%M%S')

LOG = f'pso_log_{DATASET}_{STAMP}.csv'
BEST_FILE = f'pso_best_{DATASET}_{STAMP}.json'



# TRACKING


cache = {}
trial_counter = [0]



# DECODE PARTICLE POSITION
# Convert a partcle from [0, 1]^5 into hyperparameters



def decode(x):
    return {
        # Optimised hyperparameters
        'depth': int(round(2 + x[0] * 4)),

        'hidden_size': int(
            round((300 + x[1] * 2100) / 100) * 100
        ),

        'ffn_num_layers': int(round(1 + x[2] * 2)),

        # Fixed hyperparameters
        'dropout': 0.25,
        'max_lr': 0.002
    }



# LOG TRIAL RESULTS


def log_trial(iteration, hp, score, minutes):

    new_file = trial_counter[0] == 1

    with open(LOG, 'a', newline='') as f:

        w = csv.writer(f)

        if new_file:
            w.writerow([
                'trial',
                'iteration',
                'depth',
                'hidden_size',
                'ffn_num_layers',
                'dropout',
                'max_lr',
                'val_mae',
                'minutes'
            ])

        w.writerow([
            trial_counter[0],
            iteration,
            hp['depth'],
            hp['hidden_size'],
            hp['ffn_num_layers'],
            hp['dropout'],
            hp['max_lr'],
            round(score, 5),
            round(minutes, 2)
        ])



# FITNESS FUNCTION
# Train the model and return validation MAE

def fitness(x, iteration):

    hp = decode(x)

    key = tuple(sorted(hp.items()))

    # Avoid training identical hyperparameter combinations twice
    if key in cache:
        return cache[key]

    t0 = time.time()

    try:

        scores = [
            train_trial(DATA_NAME, seed, hp, 'val')
            for seed in TUNE_SEEDS
        ]

        score = float(np.mean(scores))

    except Exception as e:

        print('trial failed:', e, flush=True)

        # Stop if the very first trial fails
        if trial_counter[0] == 0:
            raise

        score = FAIL_SCORE

    cache[key] = score

    trial_counter[0] += 1

    log_trial(
        iteration,
        hp,
        score,
        (time.time() - t0) / 60
    )

    print(
        f'trial {trial_counter[0]}: {hp} -> val MAE {score:.4f}',
        flush=True
    )

    return score



# MAIN PSO
# ============================================================

def main():

    rng = np.random.default_rng(PSO_SEED)

    # --------------------------------------------------------
    # 1. Initialise the swarm
    # --------------------------------------------------------

    pos = rng.random((N_PARTICLES, N_DIMS))

    vel = np.zeros((N_PARTICLES, N_DIMS))

    pbest = pos.copy()

    # Evaluate the initial particles (iteration 1)
    pbest_f = np.array([
        fitness(p, 1)
        for p in pos
    ])

    # Identify the global best particle
    g = pbest[pbest_f.argmin()].copy()

    g_f = pbest_f.min()


    # --------------------------------------------------------
    # 2. PSO ITERATIONS
    # --------------------------------------------------------

    n_moves = N_ITERS - 1

    for t in range(n_moves):

        # Calculate inertia weight
        w = W_START - (
            (W_START - W_END) * t / max(1, n_moves - 1)
        )

        # Random coefficients
        r1 = rng.random(pos.shape)

        r2 = rng.random(pos.shape)

        # Update particle velocity
        vel = (
            w * vel
            + C1 * r1 * (pbest - pos)
            + C2 * r2 * (g - pos)
        )

        # Update particle position and keep it inside [0, 1]
        pos = np.clip(pos + vel, 0, 1)

        # Evaluate the new particle positions
        for i in range(N_PARTICLES):

            f = fitness(pos[i], t + 2)

            # Update personal best
            if f < pbest_f[i]:

                pbest[i] = pos[i].copy()

                pbest_f[i] = f

                # Update global best
                if f < g_f:

                    g = pos[i].copy()

                    g_f = f

        print(
            f'iteration {t + 2}: w={w:.2f}, '
            f'best val MAE so far {g_f:.4f}',
            flush=True
        )


    # --------------------------------------------------------
    # 3. SAVE BEST RESULT
    # --------------------------------------------------------

    best = decode(g)

    print('\nBEST SETTINGS:', best, 'val MAE', round(g_f, 4))

    with open(BEST_FILE, 'w') as f:

        json.dump(
            {
                'settings': best,
                'val_mae': float(g_f),
                'tune_seeds': TUNE_SEEDS
            },
            f,
            indent=2
        )

    print('\nSaved:', BEST_FILE)

    print('Trial log:', LOG)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == '__main__':
    main()
