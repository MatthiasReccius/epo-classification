import numpy as np
import pandas as pd
import torch
import collections
from typing import NamedTuple, List, Optional
from eposcoring.models.language_model import TransformersModel
from eposcoring.dimensions.semantic_dimension import SemanticDimension
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, balanced_accuracy_score
from sklearn.covariance import ledoit_wolf


_SKL_KW = dict(average="weighted", zero_division=0)

class EPODimension(SemanticDimension):
    '''Computes an EPODimension from two sets of statements that form an 
    antonymical relationship (ie. semantic differentials).
    Leftover from previous versions:
    The EPODimension's transformation vector will be orthogonal to the subspace 
    spanned by the set of SemanticDimensions specified by make_orthogonal_to'''
    
    def __init__(
        self,
        sent_pos: str,
        sent_neg: str,
        dimension_name: str,
        language_model: TransformersModel,
        tokens_pos: List[tuple[str,int,int]] = [],
        tokens_neg: List[tuple[str,int,int]] = [],
        layers: Optional[List[int]] = [-1],
        concatenate_blocks: Optional[bool] = True,
        ortho_method: str = "averaging",
        make_orthogonal_to: Optional[List[SemanticDimension]] = None,
        polar_cats: Optional[List[str]] = None,
        polar_pairs: Optional[List[List[tuple]]] = None,
        polar_pair_names: Optional[List[List[str]]] = None,
    ):

        super().__init__(
            sent_pos,
            sent_neg,
            tokens_pos,
            tokens_neg,
            dimension_name,
            language_model,
            layers,
            concatenate_blocks,
        )

        self.ortho_method = ortho_method
        self.make_orthogonal_to = make_orthogonal_to if ortho_method == "averaging" else None
        self.polar_cats = polar_cats
        self.polar_pairs = polar_pairs
        self.polar_pair_names = polar_pair_names
        print(self.polar_pair_names)


    def __call__(self):
        """Computes the epo transformation vector.

        Args:
            None, only uses attributes.
        """

        if self.ortho_method == "pca" and self.make_orthogonal_to is None:
            print("PCA orthogonalization method selected. The resulting dimension will be orthogonal to the subspace spanned by the specified dimensions.")
            epo_vec_list = self.get_dimension_vectors()
            print(f"length of epo_vec_list: {len(epo_vec_list)}")
            # if multiple vectors are produced we reduce them to a single
            # representative. Use the specified ortho_method to combine them.
            if len(epo_vec_list) > 1:
                epo_vector = self.compute_first_principal_component(
                    epo_vec_list
                )

            else:
                epo_vector = epo_vec_list[0]

            print(epo_vector.shape)
            
        elif self.ortho_method == "averaging" and self.make_orthogonal_to is not None:    
                    
            self.positive_pole = self.get_pole_embedding(
                self.sent_pos,
                self.tokens_pos,
            )

            self.negative_pole = self.get_pole_embedding(
                self.sent_neg,
                self.tokens_neg,
            )

            epo_vector = self.compute_dimension_vector()
            
            for i, dim in enumerate(self.make_orthogonal_to):
                u = np.asarray(dim.semantic_dimension.dimension_vector).reshape(-1)
                dot = np.dot(epo_vector, u)
                print(f"dot with basis vector {i}: {dot}")

            epo_vector = self.orthogonalize(epo_vector)
            print("after orthogonalization:\n")
            for i, dim in enumerate(self.make_orthogonal_to):
                u = np.asarray(dim.semantic_dimension.dimension_vector).reshape(-1)
                dot = np.dot(epo_vector, u)
                print(f"dot with basis vector {i}: {dot}")

            # epo_vector = np.transpose(epo_vector_T)
            self.get_max_min(epo_vector)

        epo_vector = torch.tensor(epo_vector, dtype=torch.float32)

        semantic_dimension_transform = collections.namedtuple(
            "semantic_dimension", ["dimension",
                                   "dimension_vector",
                                   "max_value",
                                   "min_value"
                                   ])
        
        self.semantic_dimension = semantic_dimension_transform(
            self.dimension_name,
            epo_vector,
            self.pos_score,
            self.neg_score
            )


    def get_dimension_vectors(
        self
    ):

        """Returns a list of semantic differentials
        for the given list of positive and negative embeddings. 
        """

        self.language_model.model.to(self.device)

        dim_embed_list = []

        for pos_tuple, neg_tuple in zip(self.tokens_pos, self.tokens_neg):
            pos_pole_encoded = self.language_model.tokenizer(pos_tuple[0], return_tensors="pt",
                                                    padding=True).to(self.device)
            neg_pole_encoded = self.language_model.tokenizer(neg_tuple[0], return_tensors="pt",
                                                    padding=True).to(self.device)
            
            pos_pole_embed = self.get_embedding(pos_pole_encoded)
            neg_pole_embed = self.get_embedding(neg_pole_encoded)

            print(pos_pole_embed.shape)
            print(pos_pole_embed.shape)

            dim_embed = self.compute_dimension_vector(pos_pole_embed, neg_pole_embed)

            dim_embed_list.append(dim_embed)

        return dim_embed_list    

    def analyze_polar_pairs_pca(self, n_components: int = 10, center: bool = True) -> dict:
        """Runs pooled PCA on all polar_pairs differential vectors and returns
        individual pole projections onto each PC.

        PCA axes are estimated from the differential vectors embed(pos)-embed(neg)
        so they capture directions of maximum semantic contrast. Each pole is then
        projected individually onto those axes.

        Sign convention: PC_j is flipped when needed so that the mean projection
        of positive poles is greater than the mean projection of negative poles,
        i.e. positive poles score positive and negative poles score negative.

        Args:
            n_components: Number of PCs to retain in the output.
            center: Whether to mean-centre the differential matrix before SVD
                    (standard PCA).

        Returns:
            dict with keys:
                "loadings"           DataFrame of individual pole projections,
                                     3-level MultiIndex (category, sentence, pole)
                                     where pole is "pos" or "neg"
                "category_means"     DataFrame (category x PCs) with 2-level
                                     column MultiIndex (PC, "pos"/"neg"), showing
                                     mean projection per category and pole
                "explained_variance" Series of fraction of total variance per PC
        """
        import pandas as pd

        if self.polar_cats is None or self.polar_pairs is None:
            raise ValueError("polar_cats and polar_pairs must be set before calling analyze_polar_pairs_pca.")

        self.language_model.model.to(self.device)

        pos_embeds = []
        neg_embeds = []
        row_data = []    # (category, pos_sentence_label, neg_sentence_label)
        category_list = []

        for cat, pairs in zip(self.polar_cats, self.polar_pairs):
            for pos_tuple, neg_tuple in pairs:
                pos_embed = self.get_pole_embedding("", [pos_tuple]).cpu().numpy().flatten()
                neg_embed = self.get_pole_embedding("", [neg_tuple]).cpu().numpy().flatten()
                pos_embeds.append(pos_embed)
                neg_embeds.append(neg_embed)
                row_data.append((cat, pos_tuple[0][:60].rstrip(), neg_tuple[0][:60].rstrip()))
                category_list.append(cat)

        P = np.array(pos_embeds)   # (n_pairs, emb_dim)
        N = np.array(neg_embeds)   # (n_pairs, emb_dim)
        X = P - N                  # differential matrix for PCA

        if center:
            X = X - X.mean(axis=0)

        U, S, Vt = np.linalg.svd(X, full_matrices=False)

        n_components = min(n_components, len(S))
        components = Vt[:n_components]          # (n_components, emb_dim)

        pos_loadings = P @ components.T         # (n_pairs, n_components)
        neg_loadings = N @ components.T         # (n_pairs, n_components)

        # Flip PC_j if positive poles don't project higher than negative poles on average
        signs = np.where(
            pos_loadings.mean(axis=0) >= neg_loadings.mean(axis=0), 1.0, -1.0
        )
        pos_loadings = pos_loadings * signs
        neg_loadings = neg_loadings * signs

        explained_var = S[:n_components] ** 2 / np.sum(S ** 2)
        col_names = [f"PC{i+1} ({ev:.1%})" for i, ev in enumerate(explained_var)]

        # --- per-pole loadings DataFrame: interleaved pos/neg rows per pair ---
        rows = []
        mi_tuples = []
        for i, (cat, pos_label, neg_label) in enumerate(row_data):
            rows.append(pos_loadings[i])
            mi_tuples.append((cat, pos_label, "pos"))
            rows.append(neg_loadings[i])
            mi_tuples.append((cat, neg_label, "neg"))

        mi = pd.MultiIndex.from_tuples(mi_tuples, names=["category", "sentence", "pole"])
        df_loadings = pd.DataFrame(rows, index=mi, columns=col_names)

        # --- per-category mean loadings split by pole ---
        category_arr = np.array(category_list)
        mean_data = {}
        for cat in self.polar_cats:
            mask = category_arr == cat
            mean_data[(cat, "pos")] = pos_loadings[mask].mean(axis=0)
            mean_data[(cat, "neg")] = neg_loadings[mask].mean(axis=0)

        df_means = pd.DataFrame(mean_data, index=col_names).T
        df_means.index = pd.MultiIndex.from_tuples(df_means.index, names=["category", "pole"])

        # --- explained variance Series ---
        ev_series = pd.Series(explained_var, index=col_names, name="explained_variance")

        # Store components for potential downstream use
        self.pca_components_ = components * signs[:, np.newaxis]
        self.pca_explained_variance_ = explained_var

        return {
            "loadings": df_loadings,
            "category_means": df_means,
            "explained_variance": ev_series,
        }

    def create_epo_space(
        self,
        estimation_method: str = "lda",
        n_pca_components: int = 10,
        center: bool = True,
        clf_priors: list = None,
        cv_csv_path: str = None,
        n_cv_splits: int = 5,
        precomputed_cv_sent_embs: np.ndarray = None,
        precomputed_pos_embeds: list = None,
        precomputed_neg_embeds: list = None,
    ) -> dict:
        """PCA + two binary classifiers, one per sentiment polarity.

        PCA is always fit on the polar-pair differential matrix (P - N).
        Classifiers are then fit in one of two modes:

        CV mode (cv_csv_path provided):
            Sentences from the CV CSV are embedded (or supplied via
            precomputed_cv_sent_embs), projected onto the PCA components,
            and used as training data.  A StratifiedKFold (stratified on
            branch × true_cat) evaluates each branch classifier; the final
            classifier is fit on all CV data.

        Legacy mode (cv_csv_path=None):
            Each branch classifier is fit directly on the PCA-projected
            polar-pair pole embeddings (original behaviour).

        Args:
            estimation_method:       'lda' or 'qda'.
            n_pca_components:        Number of PCs fed into each classifier.
            center:                  Mean-centre the differential matrix before PCA.
            clf_priors:              Optional class priors for the classifier.
            cv_csv_path:             Path to the cross-validation CSV (same format
                                     as the validation CSV).  Triggers CV mode.
            n_cv_splits:             Number of folds for StratifiedKFold (default 5).
            precomputed_cv_sent_embs: Pre-computed sentence embeddings for the CV CSV
                                     (ndarray, n_sentences × emb_dim).  When supplied
                                     together with cv_csv_path the LM is not invoked.
            precomputed_pos_embeds:  Pre-computed positive-pole embeddings for the
                                     polar pairs (flat order: cat0 then cat1).
            precomputed_neg_embeds:  Counterpart for the negative pole.

        Returns:
            dict {"pos": branch_result, "neg": branch_result}.
        """
        if self.polar_cats is None or self.polar_pairs is None:
            raise ValueError("polar_cats and polar_pairs must be set before calling create_epo_space.")
        if len(self.polar_cats) != 2:
            raise ValueError(
                f"create_epo_space requires exactly 2 polar_cats; got "
                f"{len(self.polar_cats)}: {self.polar_cats}"
            )
        polar_cats = list(self.polar_cats)

        P_pca, N_pca, pca_comps, explained_var, all_row_data, all_cats = \
            self._embed_and_project_pca(
                n_pca_components, center,
                precomputed_pos_embeds=precomputed_pos_embeds,
                precomputed_neg_embeds=precomputed_neg_embeds,
            )

        if cv_csv_path is not None:
            from eposcoring.scripts.eval_lda_validation import _embed_sentences, _build_eval_table

            df_cv    = pd.read_csv(cv_csv_path)
            eval_tbl = _build_eval_table(df_cv, polar_cats)
            if eval_tbl.empty:
                raise ValueError("CV CSV has no eval points — every row is neutral on both categories.")

            if precomputed_cv_sent_embs is not None:
                sent_embs = precomputed_cv_sent_embs
            else:
                print(f"Embedding {len(df_cv)} CV sentences…")
                sent_embs = _embed_sentences(df_cv["sentence"].tolist(), self)

            X_cv_all  = sent_embs @ pca_comps.T                    # (n_sentences, k)
            X_cv_eval = X_cv_all[eval_tbl["row_idx"].values]       # (n_eval, k)

            strat_labels = eval_tbl["branch"].values + "_" + eval_tbl["true_cat"].values
            skf          = StratifiedKFold(n_splits=n_cv_splits, shuffle=True, random_state=42)
            fold_indices = list(skf.split(X_cv_eval, strat_labels))

            return {
                "pos": self._fit_lda_for_polarity(
                    estimation_method, "pos", X_cv_eval, eval_tbl, fold_indices,
                    pca_comps, explained_var, priors=clf_priors,
                ),
                "neg": self._fit_lda_for_polarity(
                    estimation_method, "neg", X_cv_eval, eval_tbl, fold_indices,
                    pca_comps, explained_var, priors=clf_priors,
                ),
            }

        # Legacy: train on polar-pair projections
        return {
            "pos": self._fit_lda_poles(
                estimation_method, "pos", P_pca, pca_comps,
                explained_var, all_row_data, all_cats, priors=clf_priors,
            ),
            "neg": self._fit_lda_poles(
                estimation_method, "neg", N_pca, pca_comps,
                explained_var, all_row_data, all_cats, priors=clf_priors,
            ),
        }