/*

Copyright (c) 2021 Ole-Christoffer Granmo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

This code implements the Convolutional Tsetlin Machine from paper arXiv:1905.09688
https://arxiv.org/abs/1905.09688

*/

#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <math.h>
#include <string.h>
#include "fast_rand.h"
#include <time.h> 

#include "ConvolutionalTsetlinMachine.h"

/* RbW: Box-Muller gaussian. fast_rand.h's normal() returns an int, so it
   cannot be used for the coin bias, which is a probability in [0,1]. */
static double coin_gauss(double mean, double sd)
{
	double u1 = (fast_rand() + 1.0) / (FAST_RAND_MAX + 2.0);
	double u2 = (fast_rand() + 1.0) / (FAST_RAND_MAX + 2.0);
	return mean + sd * sqrt(-2.0*log(u1)) * cos(2.0*M_PI*u2);
}

/* Seed both random generators used in training: fast_rand (coin fabrication,
   Bernoulli draws, feedback) and libc rand() (example shuffle, negative class).
   Must be called before the machine is created, since coins are sampled at
   creation. seed == 0 keeps the built-in default state (the original runs). */
void tm_set_seed(unsigned long long seed)
{
	if (seed == 0) return;
	mcg_state = 2 * (uint64_t)seed + 1;   /* MCG state must be odd */
	pcg32_fast();
	srand((unsigned int)seed);
}

/* Standard normal CDF and its inverse. The inverse is only needed once per
   clause at fabrication time, so plain bisection is precise enough. */
static double std_normal_cdf(double x)
{
	return 0.5 * erfc(-x / M_SQRT2);
}

static double std_normal_inv(double p)
{
	double lo = -12.0, hi = 12.0;
	for (int it = 0; it < 200; it++) {
		double mid = 0.5 * (lo + hi);
		if (std_normal_cdf(mid) < p) lo = mid; else hi = mid;
	}
	return 0.5 * (lo + hi);
}

/* RbW: draw a fresh coin bias for every coin cell (pool_size cells per
   automaton). Called once at creation and again from tm_configure_coins.
   Calling it mid-run is physically wrong -- it re-fabricates the array --
   but is the diagnostic that separates "the bias is imprecise" from "the bias
   is frozen to a specific literal and never averages out".

   Two noise models:
   - rho < 1 (paper, Eq. 5, no per-cell calibration): the critical voltage of a
     cell is Vbar + d_i + e, with d_i ~ N(0, sigma_D) fixed and e ~ N(0, sigma_C)
     per write, sigma_C = rho*sigma_tot. A cell's coin probability is then
         S_i = Phi(a + r*z_i),  r = sqrt(1-rho^2)/rho,  z_i ~ N(0,1),
     where a is set by the shared Vapp. Since E[Phi(a + r z)] = Phi(a/sqrt(1+r^2)),
     choosing a = sqrt(1+r^2)*Phi^-1(p_target) makes the array MEAN exactly
     p_target, so only the spread changes with rho, not the mean.
   - sigma_S > 0 (legacy): S_i ~ N(p_target, sigma_S), clipped.
   With rho == 1 and sigma_S == 0 every cell sits exactly at p_target. */
void tm_resample_coins(struct TsetlinMachine *tm)
{
	int use_rho = (tm->rho < 1.0);
	double r = use_rho ? sqrt(1.0 - tm->rho * tm->rho) / tm->rho : 0.0;
	size_t F = (size_t)tm->number_of_features;
	size_t P = (size_t)tm->pool_size;

	for (int j = 0; j < tm->number_of_clauses; j++) {
		double p_target = 1.0 / (tm->s + 1.0 * j * (tm->s_range - tm->s) / tm->number_of_clauses);
		double a = use_rho ? sqrt(1.0 + r * r) * std_normal_inv(p_target) : 0.0;

		for (size_t q = 0; q < P; q++) {
			double *row = &tm->coin_S[((size_t)j * P + q) * F];
			for (size_t k = 0; k < F; k++) {
				double v;
				if (use_rho) {
					v = std_normal_cdf(a + r * coin_gauss(0.0, 1.0));
				} else if (tm->sigma_S > 0.0) {
					v = coin_gauss(p_target, tm->sigma_S);
				} else {
					v = p_target;
				}
				if (v < 1e-6) v = 1e-6;
				if (v > 1.0)  v = 1.0;
				row[k] = v;
			}
		}
	}
}

/* RbW: select the coin model and pool size, reallocate coin_S and re-sample.
   Must be called before training starts. */
void tm_configure_coins(struct TsetlinMachine *tm, double rho, int pool_size)
{
	tm->rho = rho;
	tm->pool_size = pool_size < 1 ? 1 : pool_size;
	tm->pool_phase = 0;
	tm->rot_offset = 0;

	free(tm->coin_S);
	tm->coin_S = (double *)malloc(sizeof(double) * (size_t)tm->number_of_clauses * tm->pool_size * tm->number_of_features);
	tm_resample_coins(tm);
}

/* RbW diagnostic: cyclically rotate the coin pools by one clause, so clause j
   uses clause j+1's pool and clause N-1 uses clause 0's. Implemented as an
   offset, so nothing is copied and nothing new is drawn -- the multiset of
   biases is exactly preserved. What changes is which clause a given pool is
   attached to, which breaks the clause-to-cell correlation without touching
   the spread.

   Note the within-row pattern moves as a block: an automaton's new bias is
   still the bias of the same literal index, just from the neighbouring clause.
   Only the clause binding is broken, not the literal binding.

   Caveat: with s_range != s the target probability varies across clauses, so a
   rotated row is centred on its old clause's target rather than its new one.
   With the default s_range == s all rows share a target and this is exact. */
void tm_rotate_coins(struct TsetlinMachine *tm)
{
	tm->rot_offset = (tm->rot_offset + 1) % tm->number_of_clauses;
}

/* RbW diagnostic: statistics of the fabricated coin array.
   out[0] = mean of all cells, out[1] = std of all cells,
   out[2] = std over automata of the pool mean (the effective bias an
            automaton sees when cycling through its pool; ~ out[1]/sqrt(P)). */
void tm_coin_stats(struct TsetlinMachine *tm, double *out)
{
	size_t F = (size_t)tm->number_of_features;
	size_t P = (size_t)tm->pool_size;
	double sum = 0.0, sum2 = 0.0, psum = 0.0, psum2 = 0.0;
	size_t n = 0, np = 0;

	for (int j = 0; j < tm->number_of_clauses; j++) {
		for (size_t k = 0; k < F; k++) {
			double pm = 0.0;
			for (size_t q = 0; q < P; q++) {
				double v = tm->coin_S[((size_t)j * P + q) * F + k];
				sum += v; sum2 += v * v; n++;
				pm += v;
			}
			pm /= (double)P;
			psum += pm; psum2 += pm * pm; np++;
		}
	}

	double mean = sum / n;
	double pmean = psum / np;
	out[0] = mean;
	out[1] = sqrt(fmax(sum2 / n - mean * mean, 0.0));
	out[2] = sqrt(fmax(psum2 / np - pmean * pmean, 0.0));
}


/* RbW diagnostic: total number of literals currently in the include state,
   summed over all clauses. Divide by number_of_clauses for the mean. */
long tm_included_literals(struct TsetlinMachine *tm)
{
	long total = 0;
	for (int j = 0; j < tm->number_of_clauses; j++) {
		for (int k = 0; k < tm->number_of_ta_chunks; k++) {
			unsigned int pos = j*tm->number_of_ta_chunks*tm->number_of_state_bits
			                 + k*tm->number_of_state_bits + tm->number_of_state_bits-1;
			unsigned int w = tm->ta_state[pos];
			if (k == tm->number_of_ta_chunks-1) w &= tm->filter;
			while (w) { total += (w & 1u); w >>= 1; }
		}
	}
	return total;
}

struct TsetlinMachine *CreateTsetlinMachine(
	int number_of_clauses,
	int number_of_features,
	int number_of_patches,
	int number_of_ta_chunks,
	int number_of_state_bits,
	int T,
	double s,
	double s_range,
	int boost_true_positive_feedback,
	int weighted_clauses,
	int max_included_literals,
	double sigma_S
)
{
	/* Set up the Tsetlin Machine structure */

	struct TsetlinMachine *tm = (void *)malloc(sizeof(struct TsetlinMachine));

	tm->number_of_clauses = number_of_clauses;

	tm->number_of_features = number_of_features;

	tm->number_of_clause_chunks = (number_of_clauses-1)/32 + 1;

	tm->number_of_patches = number_of_patches;

	tm->clause_output = (unsigned int *)malloc(sizeof(unsigned int) * tm->number_of_clause_chunks);

	tm->drop_clause = (unsigned int *)malloc(sizeof(unsigned int) * tm->number_of_clause_chunks);

	tm->drop_literal = (unsigned int *)malloc(sizeof(unsigned int) * number_of_ta_chunks);

	tm->output_one_patches = (int *)malloc(sizeof(int) * number_of_patches);

	tm->number_of_ta_chunks = number_of_ta_chunks;

	tm->feedback_to_la = (unsigned int *)malloc(sizeof(unsigned int) * number_of_ta_chunks);

	tm->number_of_state_bits = number_of_state_bits;

	tm->ta_state = (unsigned int *)malloc(sizeof(unsigned int) * number_of_clauses * number_of_ta_chunks * number_of_state_bits);

	tm->T = T;

	tm->s = s;

	tm->s_range = s_range;

	/* RbW: allocate and sample the per-automaton coin biases. Done here rather
	   than in tm_initialize() because re-initializing the weights must not
	   re-sample the array -- a physical chip is not re-fabricated. */
	tm->sigma_S = sigma_S;
	tm->rho = 1.0;
	tm->pool_size = 1;
	tm->pool_phase = 0;
	tm->rot_offset = 0;
	tm->pool_random = 0;
	tm->coin_S = (double *)malloc(sizeof(double) * (size_t)number_of_clauses * number_of_features);
	tm_resample_coins(tm);

	tm->clause_patch = (unsigned int *)malloc(sizeof(unsigned int) * number_of_clauses);

	tm->feedback_to_clauses = (int *)malloc(sizeof(int) * tm->number_of_clause_chunks);
	
	tm->clause_weights = (unsigned int *)malloc(sizeof(unsigned int) * number_of_clauses);

	if (((number_of_features) % 32) != 0) {
		tm->filter  = (~(0xffffffff << ((number_of_features) % 32)));
	} else {
		tm->filter = 0xffffffff;
	}

	tm->boost_true_positive_feedback = boost_true_positive_feedback;

	tm->weighted_clauses = weighted_clauses;

	tm->max_included_literals = max_included_literals;
	
	tm_initialize(tm);

	return tm;
}

void tm_initialize(struct TsetlinMachine *tm)
{
	/* Set up the Tsetlin Machine structure */

	unsigned int pos = 0;
	for (int j = 0; j < tm->number_of_clauses; ++j) {
		for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
			for (int b = 0; b < tm->number_of_state_bits-1; ++b) {											
				tm->ta_state[pos] = ~0;
				pos++;
			}
			tm->ta_state[pos] = 0;
			pos++;
		}
		tm->clause_weights[j] = 1;
	}

	for (int j = 0; j < tm->number_of_clause_chunks; ++j) {
		tm->drop_clause[j] = 0;
	}

	for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
		tm->drop_literal[k] = 0;
	}
}

void tm_destroy(struct TsetlinMachine *tm)
{
	free(tm->clause_output);
	free(tm->drop_clause);
	free(tm->drop_literal);
	free(tm->output_one_patches);
	free(tm->feedback_to_la);
	free(tm->ta_state);
	free(tm->feedback_to_clauses);
	free(tm->clause_weights);
	free(tm->coin_S);
}

static inline void tm_initialize_random_streams(struct TsetlinMachine *tm, int clause)
{
	// Initialize all bits to zero	
	memset(tm->feedback_to_la, 0, tm->number_of_ta_chunks*sizeof(unsigned int));

	/* RbW: one independent Bernoulli draw per automaton, each against its own
	   coin cell bias. The original code drew the COUNT of active literals and
	   then scattered them without replacement -- an O(n/s) optimisation that
	   relies on a central generator and is unavailable when every cell emits
	   its own bit in parallel. */
	/* RbW: clause j uses the pool of clause (j + rot_offset) mod N, and within
	   that pool the cell selected by the chip-wide pool_phase counter. */
	size_t src = (size_t)((clause + tm->rot_offset) % tm->number_of_clauses);
	size_t F = (size_t)tm->number_of_features;

	if (tm->pool_random && tm->pool_size > 1) {
		/* Diagnostic: every draw of every automaton picks an independent random
		   cell of its pool, instead of the chip-wide counter. */
		const double *pool = &tm->coin_S[src * tm->pool_size * F];
		for (size_t f = 0; f < F; f++) {
			size_t q = fast_rand() % (unsigned int)tm->pool_size;
			if (((double)fast_rand()) / ((double)FAST_RAND_MAX) < pool[q * F + f]) {
				tm->feedback_to_la[f / 32] |= 1u << (f % 32);
			}
		}
		return;
	}

	const double *S = &tm->coin_S[(src * tm->pool_size + tm->pool_phase) * F];

	for (int f = 0; f < tm->number_of_features; f++) {
		if (((double)fast_rand()) / ((double)FAST_RAND_MAX) < S[f]) {
			tm->feedback_to_la[f / 32] |= 1u << (f % 32);
		}
	}
}

// Counts the number of included literals of a clause
int tm_number_of_include_actions(struct TsetlinMachine *tm, int clause)
{	
	unsigned int clause_pos = clause*tm->number_of_ta_chunks*tm->number_of_state_bits;
	unsigned int *ta_state = &tm->ta_state[clause_pos];

	int number_of_include_actions = 0;
	for (int k = 0; k < tm->number_of_ta_chunks-1; ++k) {
		unsigned int ta_pos = k*tm->number_of_state_bits + tm->number_of_state_bits-1;
		number_of_include_actions += __builtin_popcount(ta_state[ta_pos]);
	}

	unsigned int ta_pos = (tm->number_of_ta_chunks-1)*tm->number_of_state_bits + tm->number_of_state_bits-1;
	number_of_include_actions += __builtin_popcount(ta_state[ta_pos] & tm->filter);

	return(number_of_include_actions);
}

// Increment the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
static inline void tm_inc(struct TsetlinMachine *tm, int clause, int chunk, unsigned int active)
{
	unsigned int carry, carry_next;

	unsigned int *ta_state = &tm->ta_state[clause*tm->number_of_ta_chunks*tm->number_of_state_bits + chunk*tm->number_of_state_bits];

	carry = active;
	for (int b = 0; b < tm->number_of_state_bits; ++b) {
		carry_next = ta_state[b] & carry; // Sets carry bits (overflow) passing on to next bit
		ta_state[b] = ta_state[b] ^ carry; // Performs increments with XOR
		carry = carry_next;
	}

	if (carry > 0) {
		for (int b = 0; b < tm->number_of_state_bits; ++b) {
			ta_state[b] |= carry;
		}
	} 	
}

// Decrement the states of each of those 32 Tsetlin Automata flagged in the active bit vector.
static inline void tm_dec(struct TsetlinMachine *tm, int clause, int chunk, unsigned int active)
{
	unsigned int carry, carry_next;

	unsigned int *ta_state = &tm->ta_state[clause*tm->number_of_ta_chunks*tm->number_of_state_bits + chunk*tm->number_of_state_bits];

	carry = active;
	for (int b = 0; b < tm->number_of_state_bits; ++b) {
		carry_next = (~ta_state[b]) & carry; // Sets carry bits (overflow) passing on to next bit
		ta_state[b] = ta_state[b] ^ carry; // Performs increments with XOR
		carry = carry_next;
	}

	if (carry > 0) {
		for (int b = 0; b < tm->number_of_state_bits; ++b) {
			ta_state[b] &= ~carry;
		}
	} 
}

/* RbW diagnostic: decrement every automaton by one, saturating at zero.
   Intended as a periodic anneal to release literals that became stuck on
   include because their coin cell sits systematically low. Note this is a
   TSETLIN-side change, not a device one -- it must be compared against a
   sigma_S=0 run with the same schedule before any gain is attributed to it. */
void tm_decrement_all(struct TsetlinMachine *tm)
{
	for (int j = 0; j < tm->number_of_clauses; j++) {
		for (int k = 0; k < tm->number_of_ta_chunks; k++) {
			unsigned int active = (k == tm->number_of_ta_chunks-1) ? tm->filter : ~0u;
			tm_dec(tm, j, k, active);
		}
	}
}

/* Sum up the votes for each class */
static inline int sum_up_class_votes(struct TsetlinMachine *tm)
{
	int class_sum = 0;

	for (int j = 0; j < tm->number_of_clauses; j++) {
		int clause_chunk = j / 32;
		int clause_pos = j % 32;

		if (j % 2 == 0) {
			class_sum += tm->clause_weights[j] * ((tm->clause_output[clause_chunk] & (1 << clause_pos)) > 0);
		} else {
			class_sum -= tm->clause_weights[j] * ((tm->clause_output[clause_chunk] & (1 << clause_pos)) > 0);
		}	
	}

	class_sum = (class_sum > (tm->T)) ? (tm->T) : class_sum;
	class_sum = (class_sum < -(tm->T)) ? -(tm->T) : class_sum;

	return class_sum;
}

/* Calculate the output of each clause using the actions of each Tsetline Automaton. */
static inline void tm_calculate_clause_output(struct TsetlinMachine *tm, unsigned int *Xi, int predict)
{
	int output_one_patches_count;

	unsigned int *ta_state = tm->ta_state;

	for (int j = 0; j < tm->number_of_clause_chunks; j++) {
		tm->clause_output[j] = 0;
	}

	for (int j = 0; j < tm->number_of_clauses; j++) {
		unsigned int clause_chunk = j / 32;
		unsigned int clause_chunk_pos = j % 32;

		if ((tm->drop_clause[clause_chunk] & (1 << clause_chunk_pos))) {
			continue;
		}

		output_one_patches_count = 0;
		for (int patch = 0; patch < tm->number_of_patches; ++patch) {
			unsigned int output = 1;
			unsigned int all_exclude = 1;
			for (int k = 0; k < tm->number_of_ta_chunks-1; k++) {
				unsigned int pos = j*tm->number_of_ta_chunks*tm->number_of_state_bits + k*tm->number_of_state_bits + tm->number_of_state_bits-1;
				output = output && (ta_state[pos] & (Xi[patch*tm->number_of_ta_chunks + k] | tm->drop_literal[k])) == ta_state[pos];

				if (!output) {
					break;
				}
				all_exclude = all_exclude && (ta_state[pos] == 0);
			}

			unsigned int pos = j*tm->number_of_ta_chunks*tm->number_of_state_bits + (tm->number_of_ta_chunks-1)*tm->number_of_state_bits + tm->number_of_state_bits-1;
			output = output &&
				(ta_state[pos] & (Xi[patch*tm->number_of_ta_chunks + tm->number_of_ta_chunks - 1] | tm->drop_literal[tm->number_of_ta_chunks - 1]) & tm->filter) ==
				(ta_state[pos] & tm->filter);

			all_exclude = all_exclude && ((ta_state[pos] & tm->filter) == 0);

			output = output && !(predict == PREDICT && all_exclude == 1);

			if (output) {
				tm->output_one_patches[output_one_patches_count] = patch;
				output_one_patches_count++;
			}
		}
	
		if (output_one_patches_count > 0) {
			unsigned int clause_chunk = j / 32;
			unsigned int clause_chunk_pos = j % 32;

 			tm->clause_output[clause_chunk] |= (1 << clause_chunk_pos);

 			int patch_id = fast_rand() % output_one_patches_count;
	 		tm->clause_patch[j] = tm->output_one_patches[patch_id];
 		}
 	}
}

/******************************************/
/*** Online Training of Tsetlin Machine ***/
/******************************************/

// The Tsetlin Machine can be trained incrementally, one training example at a time.
// Use this method directly for online and incremental training.

// void tm_update_clauses(struct TsetlinMachine *tm, unsigned int *Xi, int class_sum, int target)
// {
// 	unsigned int *ta_state = tm->ta_state;

// 	for (int j = 0; j < tm->number_of_clause_chunks; j++) {
// 	 	tm->feedback_to_clauses[j] = 0;
// 	}

// 	for (int j = 0; j < tm->number_of_clauses; j++) {
// 		unsigned int clause_chunk = j / 32;
// 		unsigned int clause_chunk_pos = j % 32;

// 		if ((tm->drop_clause[clause_chunk] & (1 << clause_chunk_pos))) {
// 			continue;
// 		}

// 	 	tm->feedback_to_clauses[clause_chunk] |= (((float)fast_rand())/((float)FAST_RAND_MAX) <= (1.0/(tm->T*2))*(tm->T + (1 - 2*target)*class_sum)) << clause_chunk_pos;
// 	}

// 	for (int j = 0; j < tm->number_of_clauses; j++) {
// 		unsigned int clause_chunk = j / 32;
// 		unsigned int clause_chunk_pos = j % 32;

// 		if (!(tm->feedback_to_clauses[clause_chunk] & (1 << clause_chunk_pos))) {
// 			continue;
// 		}
		
// 		if ((2*target-1) * (1 - 2 * (j & 1)) == -1) {
// 			if ((tm->clause_output[clause_chunk] & (1 << clause_chunk_pos)) > 0) {
// 				// Type II Feedback
				
// 				if (tm->weighted_clauses && tm->clause_weights[j] > 1) {
// 					tm->clause_weights[j]--;
// 				}

// 				for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
// 					int patch = tm->clause_patch[j];
// 					unsigned int pos = j*tm->number_of_ta_chunks*tm->number_of_state_bits + k*tm->number_of_state_bits + tm->number_of_state_bits-1;

// 					tm_inc(tm, j, k, (~tm->drop_literal[k]) & (~Xi[patch*tm->number_of_ta_chunks + k]) & (~ta_state[pos]));
// 				}
// 			}
// 		} else if ((2*target-1) * (1 - 2 * (j & 1)) == 1) {
// 			// Type I Feedback

// 			tm_initialize_random_streams(tm, j);

// 			if (((tm->clause_output[clause_chunk] & (1 << clause_chunk_pos)) > 0) && (tm_number_of_include_actions(tm, j) <= tm->max_included_literals)) {
// 				// Type Ia Feedback

// 				if (tm->weighted_clauses) {
// 					tm->clause_weights[j]++;
// 				}
				
// 				for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
// 					int patch = tm->clause_patch[j];
// 					if (tm->boost_true_positive_feedback == 1) {
// 		 				tm_inc(tm, j, k, (~tm->drop_literal[k]) & Xi[patch*tm->number_of_ta_chunks + k]);
// 					} else {
// 						tm_inc(tm, j, k, (~tm->drop_literal[k]) & Xi[patch*tm->number_of_ta_chunks + k] & (~tm->feedback_to_la[k]));
// 					}
		 			
// 		 			tm_dec(tm, j, k, (~tm->drop_literal[k]) & (~Xi[patch*tm->number_of_ta_chunks + k]) & tm->feedback_to_la[k]);
// 				}
// 			} else {
// 				// Type Ib Feedback
				
// 				for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
// 					tm_dec(tm, j, k, (~tm->drop_literal[k]) & tm->feedback_to_la[k]);
// 				}
// 			}
// 		}
// 	}
// }



void tm_update_clauses(struct TsetlinMachine *tm, unsigned int *Xi, int class_sum, int target)
{
    static double total_time_seconds = 0.0;
    static long long call_count = 0;
    clock_t start_time = clock(); 
    // --------------------

    unsigned int *ta_state = tm->ta_state;

    for (int j = 0; j < tm->number_of_clause_chunks; j++) {
        tm->feedback_to_clauses[j] = 0;
    }

    for (int j = 0; j < tm->number_of_clauses; j++) {
        unsigned int clause_chunk = j / 32;
        unsigned int clause_chunk_pos = j % 32;

        if ((tm->drop_clause[clause_chunk] & (1 << clause_chunk_pos))) {
            continue;
        }

        tm->feedback_to_clauses[clause_chunk] |= (((float)fast_rand())/((float)FAST_RAND_MAX) <= (1.0/(tm->T*2))*(tm->T + (1 - 2*target)*class_sum)) << clause_chunk_pos;
    }

    for (int j = 0; j < tm->number_of_clauses; j++) {
        unsigned int clause_chunk = j / 32;
        unsigned int clause_chunk_pos = j % 32;

        if (!(tm->feedback_to_clauses[clause_chunk] & (1 << clause_chunk_pos))) {
            continue;
        }
        
        if ((2*target-1) * (1 - 2 * (j & 1)) == -1) {
            if ((tm->clause_output[clause_chunk] & (1 << clause_chunk_pos)) > 0) {
                // Type II Feedback
                
                if (tm->weighted_clauses && tm->clause_weights[j] > 1) {
                    tm->clause_weights[j]--;
                }

                for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
                    int patch = tm->clause_patch[j];
                    unsigned int pos = j*tm->number_of_ta_chunks*tm->number_of_state_bits + k*tm->number_of_state_bits + tm->number_of_state_bits-1;

                    tm_inc(tm, j, k, (~tm->drop_literal[k]) & (~Xi[patch*tm->number_of_ta_chunks + k]) & (~ta_state[pos]));
                }
            }
        } else if ((2*target-1) * (1 - 2 * (j & 1)) == 1) {
            // Type I Feedback

            tm_initialize_random_streams(tm, j);

            if (((tm->clause_output[clause_chunk] & (1 << clause_chunk_pos)) > 0) && (tm_number_of_include_actions(tm, j) <= tm->max_included_literals)) {
                // Type Ia Feedback

                if (tm->weighted_clauses) {
                    tm->clause_weights[j]++;
                }
                
                for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
                    int patch = tm->clause_patch[j];
                    if (tm->boost_true_positive_feedback == 1) {
                        tm_inc(tm, j, k, (~tm->drop_literal[k]) & Xi[patch*tm->number_of_ta_chunks + k]);
                    } else {
                        tm_inc(tm, j, k, (~tm->drop_literal[k]) & Xi[patch*tm->number_of_ta_chunks + k] & (~tm->feedback_to_la[k]));
                    }
                    
                    tm_dec(tm, j, k, (~tm->drop_literal[k]) & (~Xi[patch*tm->number_of_ta_chunks + k]) & tm->feedback_to_la[k]);
                }
            } else {
                // Type Ib Feedback
                
                for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
                    tm_dec(tm, j, k, (~tm->drop_literal[k]) & tm->feedback_to_la[k]);
                }
            }
        }
    }

    // --- END TIMING & REPORTING ---
    clock_t end_time = clock();
    double time_spent = (double)(end_time - start_time) / CLOCKS_PER_SEC;
    
    total_time_seconds += time_spent;
    call_count++;


    // if (call_count % 1000 == 0) {
    //     printf("[Timing] Samples processed: %lld | Cumulative Time in tm_update_clauses: %.4f seconds\n", call_count, total_time_seconds);
    // }
    // ------------------------------
}

void tm_update(struct TsetlinMachine *tm, unsigned int *Xi, int target)
{
	/*******************************/
	/*** Calculate Clause Output ***/
	/*******************************/

	tm_calculate_clause_output(tm, Xi, UPDATE);

	/***************************/
	/*** Sum up Clause Votes ***/
	/***************************/

	int class_sum = sum_up_class_votes(tm);

	/*********************************/
	/*** Train Individual Automata ***/
	/*********************************/
	
	tm_update_clauses(tm, Xi, class_sum, target);
}

int tm_score(struct TsetlinMachine *tm, unsigned int *Xi) {
	/*******************************/
	/*** Calculate Clause Output ***/
	/*******************************/

	tm_calculate_clause_output(tm, Xi, PREDICT);

	/***************************/
	/*** Sum up Clause Votes ***/
	/***************************/

	return sum_up_class_votes(tm);
}

int tm_ta_state(struct TsetlinMachine *tm, int clause, int ta)
{
	int ta_chunk = ta / 32;
	int chunk_pos = ta % 32;

	unsigned int pos = clause * tm->number_of_ta_chunks * tm->number_of_state_bits + ta_chunk * tm->number_of_state_bits;

	int state = 0;
	for (int b = 0; b < tm->number_of_state_bits; ++b) {
		if (tm->ta_state[pos + b] & (1 << chunk_pos)) {
			state |= 1 << b; 
		}
	}

	return state;
}

int tm_ta_action(struct TsetlinMachine *tm, int clause, int ta)
{
	int ta_chunk = ta / 32;
	int chunk_pos = ta % 32;

	unsigned int pos = clause * tm->number_of_ta_chunks * tm->number_of_state_bits + ta_chunk * tm->number_of_state_bits + tm->number_of_state_bits-1;

	return (tm->ta_state[pos] & (1 << chunk_pos)) > 0;
}

/*****************************************************/
/*** Storing and Loading of Tsetlin Machine State ****/
/*****************************************************/

void tm_get_ta_state(struct TsetlinMachine *tm, unsigned int *ta_state)
{
	int pos = 0;
	for (int j = 0; j < tm->number_of_clauses; ++j) {
		for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
			for (int b = 0; b < tm->number_of_state_bits; ++b) {
				ta_state[pos] = tm->ta_state[pos];
				pos++;
			}
		}
	}
}

void tm_set_ta_state(struct TsetlinMachine *tm, unsigned int *ta_state)
{
	int pos = 0;
	for (int j = 0; j < tm->number_of_clauses; ++j) {
		for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
			for (int b = 0; b < tm->number_of_state_bits; ++b) {
				tm->ta_state[pos] = ta_state[pos];
				pos++;
			}
		}
	}
}

void tm_get_clause_weights(struct TsetlinMachine *tm, unsigned int *clause_weights)
{
	for (int j = 0; j < tm->number_of_clauses; ++j) {
		clause_weights[j] = tm->clause_weights[j];
	}
}

void tm_set_clause_weights(struct TsetlinMachine *tm, unsigned int *clause_weights)
{
	for (int j = 0; j < tm->number_of_clauses; ++j) {
		tm->clause_weights[j] = clause_weights[j];
	}
}

void tm_get_state(struct TsetlinMachine *tm, unsigned int *clause_weights, unsigned int *ta_state)
{
	tm_get_clause_weights(tm, clause_weights);
	tm_get_ta_state(tm, ta_state);
}

void tm_set_state(struct TsetlinMachine *tm, unsigned int *clause_weights, unsigned int *ta_state)
{
	tm_set_clause_weights(tm, clause_weights);
	tm_set_ta_state(tm, ta_state);
}

/**************************************/
/*** The Regression Tsetlin Machine ***/
/**************************************/

/* Sum up the votes for each class */
static inline int sum_up_class_votes_regression(struct TsetlinMachine *tm)
{
	int class_sum = 0;

	for (int j = 0; j < tm->number_of_clauses; j++) {
		int clause_chunk = j / 32;
		int clause_pos = j % 32;

		class_sum += tm->clause_weights[j] * ((tm->clause_output[clause_chunk] & (1 << clause_pos)) > 0);
		
	}
	class_sum = (class_sum > (tm->T)) ? (tm->T) : class_sum;

	return class_sum;
}

// The Tsetlin Machine can be trained incrementally, one training example at a time.
// Use this method directly for online and incremental training.

void tm_update_regression(struct TsetlinMachine *tm, unsigned int *Xi, int target)
{
	unsigned int *ta_state = tm->ta_state;

	/*******************************/
	/*** Calculate Clause Output ***/
	/*******************************/

	tm_calculate_clause_output(tm, Xi, UPDATE);

	/***************************/
	/*** Sum up Clause Votes ***/
	/***************************/

	int class_sum = sum_up_class_votes_regression(tm);

	/*********************************/
	/*** Train Individual Automata ***/
	/*********************************/
	
	// Calculate feedback to clauses

	int prediction_error = class_sum - target; 

	for (int j = 0; j < tm->number_of_clause_chunks; j++) {
	 	tm->feedback_to_clauses[j] = 0;
	}

	for (int j = 0; j < tm->number_of_clauses; j++) {
		unsigned int clause_chunk = j / 32;
		unsigned int clause_chunk_pos = j % 32;

	 	tm->feedback_to_clauses[clause_chunk] |= (((float)fast_rand())/((float)FAST_RAND_MAX) <= pow(1.0*prediction_error/tm->T, 2)) << clause_chunk_pos;
	}

	for (int j = 0; j < tm->number_of_clauses; j++) {
		unsigned int clause_chunk = j / 32;
		unsigned int clause_chunk_pos = j % 32;

		if (!(tm->feedback_to_clauses[clause_chunk] & (1 << clause_chunk_pos))) {
			continue;
		}
		
		if (prediction_error > 0) {
			if ((tm->clause_output[clause_chunk] & (1 << clause_chunk_pos)) > 0) {
				// Type II Feedback
				
				if (tm->weighted_clauses && tm->clause_weights[j] > 1) {
					tm->clause_weights[j]--;
				}

				for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
					int patch = tm->clause_patch[j];
					unsigned int pos = j*tm->number_of_ta_chunks*tm->number_of_state_bits + k*tm->number_of_state_bits + tm->number_of_state_bits-1;

					tm_inc(tm, j, k, (~Xi[patch*tm->number_of_ta_chunks + k]) & (~ta_state[pos]));
				}
			}
		} else if (prediction_error < 0) {
			// Type I Feedback

			tm_initialize_random_streams(tm, j);

			if (((tm->clause_output[clause_chunk] & (1 << clause_chunk_pos)) > 0) && (tm_number_of_include_actions(tm, j) <= tm->max_included_literals)) {
				// Type Ia Feedback
				
				if (tm->weighted_clauses) {
					tm->clause_weights[j]++;
				}
				
				for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
					int patch = tm->clause_patch[j];
					if (tm->boost_true_positive_feedback == 1) {
		 				tm_inc(tm, j, k, Xi[patch*tm->number_of_ta_chunks + k]);
					} else {
						tm_inc(tm, j, k, Xi[patch*tm->number_of_ta_chunks + k] & (~tm->feedback_to_la[k]));
					}
		 			
		 			tm_dec(tm, j, k, (~Xi[patch*tm->number_of_ta_chunks + k]) & tm->feedback_to_la[k]);
				}
			} else {
				// Type Ib Feedback
				
				for (int k = 0; k < tm->number_of_ta_chunks; ++k) {
					tm_dec(tm, j, k, tm->feedback_to_la[k]);
				}
			}
		}
	}
}

void tm_fit_regression(struct TsetlinMachine *tm, unsigned int *X, int *y, int number_of_examples, int epochs)
{
	unsigned int step_size = tm->number_of_patches * tm->number_of_ta_chunks;

	for (int epoch = 0; epoch < epochs; epoch++) {
		// Add shuffling here...
		unsigned int pos = 0;
		for (int i = 0; i < number_of_examples; i++) {
			tm_update_regression(tm, &X[pos], y[i]);
			pos += step_size;
		}
	}
}

int tm_score_regression(struct TsetlinMachine *tm, unsigned int *Xi) {
	/*******************************/
	/*** Calculate Clause Output ***/
	/*******************************/

	tm_calculate_clause_output(tm, Xi, PREDICT);

	/***************************/
	/*** Sum up Clause Votes ***/
	/***************************/

	return sum_up_class_votes_regression(tm);
}

/******************************/
/*** Predict y for inputs X ***/
/******************************/

void tm_predict_regression(struct TsetlinMachine *tm, unsigned int *X, int *y, int number_of_examples)
{
	unsigned int step_size = tm->number_of_patches * tm->number_of_ta_chunks;

	unsigned int pos = 0;
	for (int l = 0; l < number_of_examples; l++) {
		// Identify class with largest output
		y[l] = tm_score_regression(tm, &X[pos]);
		
		pos += step_size;
	}
	
	return;
}