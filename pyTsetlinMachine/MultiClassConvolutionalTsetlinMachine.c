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
#include <math.h>

#include "MultiClassConvolutionalTsetlinMachine.h"

/**************************************/
/*** The Convolutional Tsetlin Machine ***/
/**************************************/

/*** Initialize Tsetlin Machine ***/
struct MultiClassTsetlinMachine *CreateMultiClassTsetlinMachine(
	int number_of_classes,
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
	float clause_drop_p,
	float literal_drop_p,
	int max_included_literals,
	double sigma_S
)
{
	struct MultiClassTsetlinMachine *mc_tm = NULL;

	mc_tm = (void *)malloc(sizeof(struct MultiClassTsetlinMachine));

	mc_tm->number_of_classes = number_of_classes;
	mc_tm->tsetlin_machines = (void *)malloc(sizeof(struct TsetlinMachine *)* number_of_classes);
	for (int i = 0; i < number_of_classes; i++) {
		mc_tm->tsetlin_machines[i] = CreateTsetlinMachine(number_of_clauses, number_of_features, number_of_patches, number_of_ta_chunks, number_of_state_bits, T, s, s_range, boost_true_positive_feedback, weighted_clauses, max_included_literals, sigma_S);
	}
	
	mc_tm->number_of_patches = number_of_patches;

	mc_tm->number_of_ta_chunks = number_of_ta_chunks;

	mc_tm->number_of_state_bits = number_of_state_bits;

	mc_tm->clause_drop_p = clause_drop_p;

	mc_tm->literal_drop_p = literal_drop_p;

	mc_tm->pool_size = 1;
	mc_tm->pool_phase = 0;
	mc_tm->rot_every = 0;
	mc_tm->examples_seen = 0;

	return mc_tm;
}

void mc_tm_initialize(struct MultiClassTsetlinMachine *mc_tm)
{
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		tm_initialize(mc_tm->tsetlin_machines[i]);
	}
}

void mc_tm_resample_coins(struct MultiClassTsetlinMachine *mc_tm)
{
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		tm_resample_coins(mc_tm->tsetlin_machines[i]);
	}
}

void mc_tm_rotate_coins(struct MultiClassTsetlinMachine *mc_tm)
{
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		tm_rotate_coins(mc_tm->tsetlin_machines[i]);
	}
}

void mc_tm_configure_coins(struct MultiClassTsetlinMachine *mc_tm, double rho, int pool_size, long long rot_every)
{
	mc_tm->pool_size = pool_size < 1 ? 1 : pool_size;
	mc_tm->pool_phase = 0;
	mc_tm->rot_every = rot_every < 0 ? 0 : rot_every;
	mc_tm->examples_seen = 0;
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		tm_configure_coins(mc_tm->tsetlin_machines[i], rho, mc_tm->pool_size);
	}
}

void mc_tm_set_pool_random(struct MultiClassTsetlinMachine *mc_tm, int pool_random)
{
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		mc_tm->tsetlin_machines[i]->pool_random = pool_random;
	}
}

/* out[0..2] as in tm_coin_stats, pooled over all classes (classes have equal
   size, so averaging the per-class means and variances is exact). */
void mc_tm_coin_stats(struct MultiClassTsetlinMachine *mc_tm, double *out)
{
	/* Combine per-class (mean, std) via E[x^2] = std^2 + mean^2. The pool-mean
	   statistic has the same overall mean as the cells, so it combines the
	   same way. */
	double m = 0.0, ex2 = 0.0, pex2 = 0.0;
	double cls[3];
	int C = mc_tm->number_of_classes;

	for (int i = 0; i < C; i++) {
		tm_coin_stats(mc_tm->tsetlin_machines[i], cls);
		m    += cls[0];
		ex2  += cls[1] * cls[1] + cls[0] * cls[0];
		pex2 += cls[2] * cls[2] + cls[0] * cls[0];
	}
	m /= C;
	out[0] = m;
	out[1] = sqrt(fmax(ex2 / C - m * m, 0.0));
	out[2] = sqrt(fmax(pex2 / C - m * m, 0.0));
}

void mc_tm_decrement_all(struct MultiClassTsetlinMachine *mc_tm)
{
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		tm_decrement_all(mc_tm->tsetlin_machines[i]);
	}
}

long mc_tm_included_literals(struct MultiClassTsetlinMachine *mc_tm)
{
	long total = 0;
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		total += tm_included_literals(mc_tm->tsetlin_machines[i]);
	}
	return total;
}

void mc_tm_destroy(struct MultiClassTsetlinMachine *mc_tm)
{
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		tm_destroy(mc_tm->tsetlin_machines[i]);

		free(mc_tm->tsetlin_machines[i]);
	}
	free(mc_tm->tsetlin_machines);
}

/***********************************/
/*** Predict classes of inputs X ***/
/***********************************/

void mc_tm_predict(struct MultiClassTsetlinMachine *mc_tm, unsigned int *X, int *y, int number_of_examples)
{
	int max_class;
	int max_class_sum;

	unsigned int step_size = mc_tm->number_of_patches * mc_tm->number_of_ta_chunks;

	unsigned int pos = 0;

	for (int l = 0; l < number_of_examples; l++) {
		// Identify class with largest output
		max_class_sum = tm_score(mc_tm->tsetlin_machines[0], &X[pos]);
		max_class = 0;
		for (int i = 1; i < mc_tm->number_of_classes; i++) {	
			int class_sum = tm_score(mc_tm->tsetlin_machines[i], &X[pos]);
			if (max_class_sum < class_sum) {
				max_class_sum = class_sum;
				max_class = i;
			}
		}

		y[l] = max_class;

		pos += step_size;
	}
	
	return;
}

/******************************************/
/*** Online Training of Tsetlin Machine ***/
/******************************************/

// The Tsetlin Machine can be trained incrementally, one training example at a time.
// Use this method directly for online and incremental training.

void mc_tm_update(struct MultiClassTsetlinMachine *mc_tm, unsigned int *Xi, int target_class)
{
	/* RbW: every automaton on the chip reads the same cell index of its pool
	   for this example. Written into every class so all TMs agree. */
	for (int i = 0; i < mc_tm->number_of_classes; i++) {
		mc_tm->tsetlin_machines[i]->pool_phase = mc_tm->pool_phase;
	}

	tm_update(mc_tm->tsetlin_machines[target_class], Xi, 1);

	// Randomly pick one of the other classes, for pairwise learning of class output 
	unsigned int negative_target_class = (unsigned int)mc_tm->number_of_classes * 1.0*rand()/((unsigned int)RAND_MAX + 1);
	while (negative_target_class == target_class) {
		negative_target_class = (unsigned int)mc_tm->number_of_classes * 1.0*rand()/((unsigned int)RAND_MAX + 1);
	}
	tm_update(mc_tm->tsetlin_machines[negative_target_class], Xi, 0);

	/* RbW: advance the chip-wide pool counter once per example, and rotate
	   the pools by one clause every rot_every examples. */
	mc_tm->pool_phase = (mc_tm->pool_phase + 1) % mc_tm->pool_size;
	mc_tm->examples_seen++;
	if (mc_tm->rot_every > 0 && mc_tm->examples_seen % mc_tm->rot_every == 0) {
		mc_tm_rotate_coins(mc_tm);
	}
}

/**********************************************/
/*** Batch Mode Training of Tsetlin Machine ***/
/**********************************************/

static void shuffle(int *array, size_t n)
{
	size_t i;
	for (i = 0; i < n - 1; i++) {
		size_t j = i + rand() / (RAND_MAX / (n - i) + 1);
		int t = array[j];
		array[j] = array[i];
		array[i] = t;
	}
}

void mc_tm_fit(struct MultiClassTsetlinMachine *mc_tm, unsigned int *X, int *y, int number_of_examples, int epochs)
{
	int *index = (int *)malloc(sizeof(int)*number_of_examples);
	for (int i = 0; i < number_of_examples; i++) {
	    index[i] = i;
	}
	
	for (int epoch = 0; epoch < epochs; epoch++) {
		shuffle(index, number_of_examples);
		
		for (int i = 0; i < mc_tm->number_of_classes; i++) {
			struct TsetlinMachine *tm = mc_tm->tsetlin_machines[i];

			/********************/
			/*** Drop Clauses ***/
			/********************/

			for (int j = 0; j < tm->number_of_clause_chunks; j++) {
			 	tm->drop_clause[j] = 0;
			}

			for (int j = 0; j < tm->number_of_clauses; j++) {
				if (((float)rand())/((float)RAND_MAX) < mc_tm->clause_drop_p) {
					unsigned int clause_chunk = j / 32;
					unsigned int clause_chunk_pos = j % 32;
					tm->drop_clause[clause_chunk] |= (1 << clause_chunk_pos);
				}
			}

			/********************/
			/*** Drop Literal ***/
			/********************/

			for (int k = 0; k < tm->number_of_ta_chunks; k++) {
			 	tm->drop_literal[k] = 0;
			}

			for (int k = 0; k < tm->number_of_features; k++) {
				if (((float)rand())/((float)RAND_MAX) < mc_tm->literal_drop_p) {
					unsigned int ta_chunk = k / 32;
					unsigned int ta_chunk_pos = k % 32;
					tm->drop_literal[ta_chunk] |= (1 << ta_chunk_pos);
				}
			}
		}

		unsigned int pos = 0;
		for (int i = 0; i < number_of_examples; i++) {
			mc_tm_update(mc_tm, &X[index[i]*mc_tm->number_of_patches*mc_tm->number_of_ta_chunks], y[index[i]]);
		}

		/************************************/
		/*** Turn Off Drop Clause/Literal ***/
		/************************************/

		for (int i = 0; i < mc_tm->number_of_classes; i++) {
			struct TsetlinMachine *tm = mc_tm->tsetlin_machines[i];

			for (int j = 0; j < tm->number_of_clause_chunks; j++) {
			 	tm->drop_clause[j] = 0;
			}
		
			for (int k = 0; k < tm->number_of_ta_chunks; k++) {
			 	tm->drop_literal[k] = 0;
			}
		}
	}
	
	free(index);
}

int mc_tm_ta_state(struct MultiClassTsetlinMachine *mc_tm, int class, int clause, int ta)
{
	return tm_ta_state(mc_tm->tsetlin_machines[class], clause, ta);
}

int mc_tm_ta_action(struct MultiClassTsetlinMachine *mc_tm, int class, int clause, int ta)
{
	return tm_ta_action(mc_tm->tsetlin_machines[class], clause, ta);
}

void mc_tm_clause_configuration(struct MultiClassTsetlinMachine *mc_tm, int class, int clause, unsigned int *clause_configuration)
{
	for (int k = 0; k < mc_tm->tsetlin_machines[class]->number_of_features; ++k) {
		clause_configuration[k] = tm_ta_action(mc_tm->tsetlin_machines[class], clause, k);
	}

	return;
}

/*****************************************************/
/*** Storing and Loading of Tsetlin Machine State ****/
/*****************************************************/

void mc_tm_get_state(struct MultiClassTsetlinMachine *mc_tm, int class, unsigned int *clause_weights, unsigned int *ta_state)
{
	tm_get_ta_state(mc_tm->tsetlin_machines[class], ta_state);
	tm_get_clause_weights(mc_tm->tsetlin_machines[class], clause_weights);

	return;
}

void mc_tm_set_state(struct MultiClassTsetlinMachine *mc_tm, int class, unsigned int *clause_weights, unsigned int *ta_state)
{
	tm_set_ta_state(mc_tm->tsetlin_machines[class], ta_state);
	tm_set_clause_weights(mc_tm->tsetlin_machines[class], clause_weights);

	return;
}

/******************************************************************************/
/*** Clause Based Transformation of Input Examples for Multi-layer Learning ***/
/******************************************************************************/

void mc_tm_transform(struct MultiClassTsetlinMachine *mc_tm, unsigned int *X,  unsigned int *X_transformed, int invert, int number_of_examples)
{
	unsigned int step_size = mc_tm->number_of_patches * mc_tm->number_of_ta_chunks;

	unsigned long pos = 0;
	unsigned long transformed_feature = 0;
	for (int l = 0; l < number_of_examples; l++) {
		for (int i = 0; i < mc_tm->number_of_classes; i++) {	
			tm_score(mc_tm->tsetlin_machines[i], &X[pos]);

			for (int j = 0; j < mc_tm->tsetlin_machines[i]->number_of_clauses; ++j) {
				int clause_chunk = j / 32;
				int clause_pos = j % 32;

				int clause_output = (mc_tm->tsetlin_machines[i]->clause_output[clause_chunk] & (1 << clause_pos)) > 0;
	
				if (clause_output && !invert) {
					X_transformed[transformed_feature] = 1;
				} else if (!clause_output && invert) {
					X_transformed[transformed_feature] = 1;
				} else {
					X_transformed[transformed_feature] = 0;
				}

				transformed_feature++;
			} 
		}
		pos += step_size;
	}
	
	return;
}