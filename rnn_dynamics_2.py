import jax
import jax.numpy as jnp
from jax import random 
import optax
from AdversarialInhibitoryGating.flip_flop_task import generate_flip_flop_data
from matplotlib import pyplot as plt 

# --- Constants & Configuration ---
N_E = 600
N_I = int(N_E/4)
N_IN, N_OUT = 3, 3 
L_RATE = 1e-3
MOMENTUM_ETA = 0.95  # How much of the old statistical trace to keep

# --- Initialization ---
def init_ei_param(key, n_in, n_e, n_i, n_out):
    k1, k2, k3, k4, k5, k6 = random.split(key, 6)
    scale_ee = 1.2 / jnp.sqrt(n_e)
    scale_ii = 1.0 / jnp.sqrt(n_i)
    scale_ie = 1.0 / jnp.sqrt(n_e)
    scale_ei = 1.0 / jnp.sqrt(n_i)

    return {
        "W_ee" : jnp.abs(random.normal(k1, (n_e, n_e))) * scale_ee,
        "W_ii" : -jnp.abs(random.normal(k4, (n_i, n_i))) * scale_ii,
        "W_ie" : jnp.abs(random.normal(k2, (n_i, n_e))) * scale_ie,
        "W_ei" : -jnp.abs(random.normal(k3, (n_e, n_i))) * scale_ei,
        "W_in" : random.normal(k5, (n_e + n_i, n_in)) * 2.0,
        "W_out": random.normal(k6, (n_out, n_e)) * (1.0 / jnp.sqrt(n_e))
    }

# --- Rate-Based Dynamics ---
def ei_step(params, states, x_t, n_e, n_i, dt=1.0, tau=10.0, g=1.1):
    h_e, h_i = states
    decay = dt / tau
    
    rec_e = g * (jnp.dot(params["W_ee"], h_e) + jnp.dot(params['W_ei'], h_i))
    rec_i = g * (jnp.dot(params["W_ie"], h_e) + jnp.dot(params['W_ii'], h_i))
    
    W_in_e, W_in_i = params['W_in'][:n_e, :], params['W_in'][n_e:, :]
    
    target_h_e = jnp.tanh(rec_e + jnp.dot(W_in_e, x_t))
    target_h_i = jnp.tanh(rec_i + jnp.dot(W_in_i, x_t))
    
    new_h_e = (1 - decay) * h_e + decay * target_h_e
    new_h_i = (1 - decay) * h_i + decay * target_h_i
    
    return (new_h_e, new_h_i), new_h_e  

def predict(params, inputs, n_e, n_i):
    def single_sequence_predict(inp):
        init_state = (jnp.zeros((n_e,)), jnp.zeros((n_i,)))
        _, h_e_history = jax.lax.scan(lambda s, x: ei_step(params, s, x, n_e, n_i), init_state, inp)
        preds = jnp.dot(h_e_history, params["W_out"].T)
        return preds, h_e_history

    return jax.vmap(single_sequence_predict)(inputs)

# --- Bio-Plausible Statistics Tracking ---
def update_running_statistics(h_e_flat, mu_old, cov_old, eta=MOMENTUM_ETA):
    # h_e_flat: (Batch * Time, N_E)
    current_mu = jnp.mean(h_e_flat, axis=0)
    mu_new = eta * mu_old + (1 - eta) * current_mu
    
    # Center using current mean for the covariance update
    centered = h_e_flat - mu_new
    current_cov = jnp.dot(centered.T, centered) / h_e_flat.shape[0]
    cov_new = eta * cov_old + (1 - eta) * current_cov
    
    return mu_new, cov_new

# --- Training Step ---
def make_train_step(optimizer, n_e, n_i):
    @jax.jit
    def train_step(params, opt_state, mu, cov, inputs, targets, alpha):
        
        # 1. Forward Pass
        preds, h_e_history = predict(params, inputs, n_e, n_i)
        h_e_flat = h_e_history.reshape(-1, n_e)

        # 2. Define E and I Losses
        def e_loss_fn(p):
            p_preds, _ = predict(p, inputs, n_e, n_i)
            return jnp.mean(jnp.square(p_preds - targets))
            
        def i_loss_fn(p):
            # Run the RNN again inside the I-loss
            _, h_e_history = predict(p, inputs, n_e, n_i)
            h_e_flat = h_e_history.reshape(-1, n_e)
            
            # Center using the batch mean for gradient flow
            # (Using the constant 'mu' might kill the gradient if not careful)
            batch_mu = jnp.mean(h_e_flat, axis=0)
            centered = h_e_flat - batch_mu
            
            # Compute current batch covariance
            curr_cov = jnp.dot(centered.T, centered) / h_e_flat.shape[0]
            
            # Correlation matrix calculation
            std = jnp.sqrt(jnp.diag(curr_cov) + 1e-8)
            corr = curr_cov / jnp.outer(std, std)
            
            identity = jnp.eye(n_e)
            return jnp.mean(jnp.square(corr - identity))

        # 3. Compute Separate Gradients
        grads_e = jax.grad(e_loss_fn)(params)
        grads_i = jax.grad(i_loss_fn)(params)
        norm_e = jnp.linalg.norm(grads_e['W_ee'])
        norm_i = jnp.linalg.norm(grads_i['W_ei'])
        # Combined logic: E solves task, I decorrelates E
        combined_grads = {
            'W_ee' : grads_e['W_ee'],
            'W_ie' : grads_e['W_ie'],
            'W_out': grads_e['W_out'],
            "W_in" : grads_e["W_in"],
            "W_ei" : grads_i['W_ei'] * alpha, # Scaled by alpha adversary strength
            'W_ii' : grads_i['W_ii'] * alpha,
        }
        
        # 4. Optimizer Updates & Dale's Law
        updates, new_opt_state = optimizer.update(combined_grads, opt_state)
        updated_params = optax.apply_updates(params, updates)
        
        final_params = {
            "W_ee": jnp.maximum(0.0, updated_params["W_ee"]),
            "W_ie": jnp.maximum(0.0, updated_params["W_ie"]),
            "W_ei": jnp.minimum(0.0, updated_params["W_ei"]),
            "W_ii": jnp.minimum(0.0, updated_params["W_ii"]),
            "W_in": updated_params["W_in"],
            "W_out": updated_params["W_out"]
        }

        # 5. Update Running Stats
        new_mu, new_cov = update_running_statistics(h_e_flat, mu, cov)
        
        return final_params, new_opt_state, new_mu, new_cov, e_loss_fn(final_params), i_loss_fn(final_params), norm_e, norm_i
    
    return train_step

# --- Main Execution ---
key = jax.random.PRNGKey(0)
params = init_ei_param(key, N_IN, N_E, N_I, N_OUT)
optimizer = optax.adam(learning_rate=L_RATE)
opt_state = optimizer.init(params)

# Statistical Traces
mu = jnp.zeros(N_E)
cov = jnp.eye(N_E)

train_step = make_train_step(optimizer, N_E, N_I)

for epoch in range(10000):
    key, subkey = jax.random.split(key)
    inputs, targets = generate_flip_flop_data(subkey, 64, 50, N_OUT)
    
    # Ramp up alpha after task learning begins
    alpha = 2e4#0.5 * jnp.clip( epoch/ 200, 0.0, 1.0)
    
    params, opt_state, mu, cov, task_loss, adv_loss,norme, normi = train_step(
        params, opt_state, mu, cov, inputs, targets, alpha
    )
    
    
    if epoch % 10 == 0:
        # Check mean off-diagonal correlation as a metric for degeneracy
        std = jnp.sqrt(jnp.diag(cov) + 1e-8)
        corr = cov / jnp.outer(std, std)
        avg_corr = (jnp.sum(jnp.abs(corr)) - N_E) / (N_E**2 - N_E)
        print(f"Epoch {epoch:5d} | Task Loss: {task_loss:.5f} | Adv Loss (Corr): {adv_loss:.6f} | Alpha: {alpha:.3f} | Avg Corr: {avg_corr:.4f} | Norm E: {norme:.4f} | Norm I: {normi:.4f}")