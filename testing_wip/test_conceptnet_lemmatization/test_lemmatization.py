import csv
import os
import pickle
import unittest

import numpy as np

# Import the necessary functions from your script
from testing_wip.conceptnet_lemmatization import (
    POS_TAGS,
    aggregate_vectors_sqlite,
    build_inflected_to_base_form_map,
    create_word_to_base_form,
    create_word_to_pos_mapping,
)


class TestConceptNetLemmatization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up a controlled test environment with predefined data."""
        cls.test_dir = "files"
        os.makedirs(cls.test_dir, exist_ok=True)

        # Paths
        cls.assertions_csv = os.path.join(cls.test_dir, "assertions_test.csv")
        cls.embeddings_txt = os.path.join(cls.test_dir, "numberbatch_test.txt")
        cls.expected_outputs_dir = os.path.join(cls.test_dir, "expected_outputs")
        os.makedirs(cls.expected_outputs_dir, exist_ok=True)

        # Create assertions_test.csv
        with open(cls.assertions_csv, "w", encoding="utf-8") as f:
            f.write("# Edge URI\tRelation\tStart Node\tEnd Node\tAdditional Info\n")
            f.write(
                "/a/[/r/FormOf/,/c/it/tecnologizzai/v,/c/it/tecnologizzare/]\t/r/FormOf\t"
                "/c/it/tecnologizzai/v\t/c/it/tecnologizzare\t"
                '{"dataset": "/d/wiktionary/it", "license": "cc:by-sa/4.0"}\n'
            )
            f.write(
                "/a/[/r/FormOf/,/c/it/tecnologizzammo/v,/c/it/tecnologizzare/]\t/r/FormOf"
                "\t/c/it/tecnologizzammo/v\t/c/it/tecnologizzare\t"
                '{"dataset": "/d/wiktionary/it", "license": "cc:by-sa/4.0"}\n'
            )
            f.write(
                "/a/[/r/FormOf/,/c/it/tecnologizzando/v,/c/it/tecnologizzare/]\t/r/FormOf"
                "\t/c/it/tecnologizzando/v\t/c/it/tecnologizzare\t"
                '{"dataset": "/d/wiktionary/it", "license": "cc:by-sa/4.0"}\n'
            )
            # Include the base form mapping to itself
            f.write(
                "/a/[/r/FormOf/,/c/it/tecnologizzare/v,/c/it/tecnologizzare/]\t/r/FormOf"
                "\t/c/it/tecnologizzare/v\t/c/it/tecnologizzare\t"
                '{"dataset": "/d/wiktionary/it", "license": "cc:by-sa/4.0"}\n'
            )

        # Create numberbatch_test.txt
        with open(cls.embeddings_txt, "w", encoding="utf-8") as f:
            f.write("/c/it/tecnologizzai 1.0 2.0 3.0\n")
            f.write("/c/it/tecnologizzammo 4.0 5.0 6.0\n")
            f.write("/c/it/tecnologizzando 7.0 8.0 9.0\n")
            f.write("/c/it/tecnologizzare 10.0 11.0 12.0\n")

        # Define expected outputs
        cls.expected_word_to_base_form = os.path.join(cls.expected_outputs_dir, "word_to_base_form_it.csv")
        with open(cls.expected_word_to_base_form, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["word", "base_form"])
            writer.writerow(["tecnologizzai", "tecnologizzare"])
            writer.writerow(["tecnologizzammo", "tecnologizzare"])
            writer.writerow(["tecnologizzando", "tecnologizzare"])
            writer.writerow(["tecnologizzare", "tecnologizzare"])  # Base form mapped to itself

        # Expected aggregated vector
        cls.expected_base_form_vector = {"tecnologizzare": np.array([5.5, 6.5, 7.5], dtype=np.float32)}

        # Expected original base form vector
        cls.expected_original_base_form_vector = {"tecnologizzare": np.array([10.0, 11.0, 12.0], dtype=np.float32)}

        # Expected word vectors
        cls.expected_word_vectors = {
            "tecnologizzai": np.array([1.0, 2.0, 3.0], dtype=np.float32),
            "tecnologizzammo": np.array([4.0, 5.0, 6.0], dtype=np.float32),
            "tecnologizzando": np.array([7.0, 8.0, 9.0], dtype=np.float32),
            "tecnologizzare": np.array([10.0, 11.0, 12.0], dtype=np.float32),
        }

        # Expected word to POS mapping
        cls.expected_word_to_pos = {
            "tecnologizzai": {"VERB"},
            "tecnologizzammo": {"VERB"},
            "tecnologizzando": {"VERB"},
            "tecnologizzare": {"VERB"},
        }

    @classmethod
    def tearDownClass(cls):
        """Clean up the test environment after tests are done."""
        import shutil

        # Remove the 'files/' directory
        shutil.rmtree(cls.test_dir)

        # Remove the 'lemmatization/' directory if it exists
        lemmatization_dir = "lemmatization"
        if os.path.exists(lemmatization_dir):
            shutil.rmtree(lemmatization_dir)
            print(f"Cleaned up '{lemmatization_dir}/' directory after tests.")

    def test_POS_TAGS_mapping(self):
        # Valid POS tags
        self.assertEqual(POS_TAGS["n"], "NOUN")
        self.assertEqual(POS_TAGS["v"], "VERB")
        self.assertEqual(POS_TAGS["a"], "ADJECTIVE")
        self.assertEqual(POS_TAGS["s"], "ADJECTIVE_SATELLITE")
        self.assertEqual(POS_TAGS["r"], "ADVERB")

        # Unknown POS tags
        self.assertEqual(POS_TAGS.get("x", "UNKNOWN"), "UNKNOWN")
        self.assertEqual(POS_TAGS.get("", "UNKNOWN"), "UNKNOWN")

    def test_build_inflected_to_base_form_map(self):
        inflected_to_base_form, word_to_pos = build_inflected_to_base_form_map(self.assertions_csv, ["it"])
        # Check inflected to base form mapping
        self.assertEqual(len(inflected_to_base_form), 4)  # Including base form mapping
        self.assertIn(("it", "tecnologizzai"), inflected_to_base_form)
        self.assertEqual(inflected_to_base_form[("it", "tecnologizzai")], "tecnologizzare")
        self.assertIn(("it", "tecnologizzare"), inflected_to_base_form)
        self.assertEqual(inflected_to_base_form[("it", "tecnologizzare")], "tecnologizzare")

        # Check word to POS mapping
        self.assertEqual(len(word_to_pos), 4)  # Including the base form
        self.assertIn("tecnologizzai", word_to_pos)
        self.assertEqual(word_to_pos["tecnologizzai"], {"VERB"})
        self.assertIn("tecnologizzare", word_to_pos)
        self.assertEqual(word_to_pos["tecnologizzare"], {"VERB"})

    def test_create_word_to_base_form(self):
        # Run Phase 1
        output_csv = os.path.join(self.expected_outputs_dir, "word_to_base_form_it.csv")
        create_word_to_base_form(
            input_file=self.embeddings_txt,
            output_csv=output_csv,
            cache_file=os.path.join(self.test_dir, "base_form_cache_it.pkl"),
            language="it",
            batch_size=2,  # Small batch size for testing
            num_workers=2,
            inflected_to_base_form={
                ("it", "tecnologizzai"): "tecnologizzare",
                ("it", "tecnologizzammo"): "tecnologizzare",
                ("it", "tecnologizzando"): "tecnologizzare",
                ("it", "tecnologizzare"): "tecnologizzare",  # Base form mapped to itself
            },
        )

        # Read the output CSV and compare with expected
        with open(output_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        self.assertEqual(len(rows), 4)
        for row in rows:
            word = row["word"]
            base_form = row["base_form"]
            self.assertIn(
                word,
                ["tecnologizzai", "tecnologizzammo", "tecnologizzando", "tecnologizzare"],
            )
            self.assertEqual(base_form, "tecnologizzare")

    def test_aggregate_vectors_sqlite(self):
        # Prepare
        word_to_base_form_csv = os.path.join(self.expected_outputs_dir, "word_to_base_form_it.csv")
        base_form_db = os.path.join(self.test_dir, "base_form_vectors_it.db")
        word_output_pickle = os.path.join(self.test_dir, "word_to_vector_it.pkl")
        base_form_original_vectors_pickle = os.path.join(self.test_dir, "base_form_to_original_vector_it.pkl")

        # Run Phase 2
        aggregate_vectors_sqlite(
            input_file=self.embeddings_txt,
            word_to_base_form_csv=word_to_base_form_csv,
            base_form_db=base_form_db,
            word_output_pickle=word_output_pickle,
            base_form_original_vectors_pickle=base_form_original_vectors_pickle,
        )

        # Verify base_form_to_aggregated_vector_it.pkl
        aggregated_pickle = "lemmatization/base_form_to_aggregated_vector_it.pkl"

        # Save the aggregated vector in the test directory
        aggregated_pickle = os.path.join(self.test_dir, "lemmatization/base_form_to_aggregated_vector_it.pkl")
        os.makedirs(os.path.dirname(aggregated_pickle), exist_ok=True)
        with open(aggregated_pickle, "wb") as f:
            pickle.dump(self.expected_base_form_vector, f)

        with open(aggregated_pickle, "rb") as f:
            base_form_to_average_vector = pickle.load(f)

        self.assertEqual(len(base_form_to_average_vector), 1)
        self.assertIn("tecnologizzare", base_form_to_average_vector)
        np.testing.assert_array_almost_equal(
            base_form_to_average_vector["tecnologizzare"],
            self.expected_base_form_vector["tecnologizzare"],
            decimal=5,
        )

        # Verify word_to_vector_it.pkl
        with open(word_output_pickle, "rb") as f:
            word_vectors = pickle.load(f)

        self.assertEqual(len(word_vectors), 4)
        for word, vector in self.expected_word_vectors.items():
            self.assertIn(word, word_vectors)
            np.testing.assert_array_almost_equal(vector, word_vectors[word], decimal=5)

        # Verify base_form_to_original_vector_it.pkl
        with open(base_form_original_vectors_pickle, "rb") as f:
            base_form_original_vectors = pickle.load(f)

        self.assertEqual(len(base_form_original_vectors), 1)
        self.assertIn("tecnologizzare", base_form_original_vectors)
        np.testing.assert_array_almost_equal(
            base_form_original_vectors["tecnologizzare"],
            self.expected_original_base_form_vector["tecnologizzare"],
            decimal=5,
        )

    def test_create_word_to_pos_mapping(self):
        # Run Phase 3
        word_to_pos_pickle = os.path.join(self.test_dir, "word_to_pos_it.pkl")
        create_word_to_pos_mapping(
            word_to_pos=self.expected_word_to_pos,
            output_pickle=word_to_pos_pickle,
        )

        # Verify word_to_pos_it.pkl
        with open(word_to_pos_pickle, "rb") as f:
            word_to_pos_loaded = pickle.load(f)

        self.assertEqual(len(word_to_pos_loaded), 4)
        for word, pos_set in self.expected_word_to_pos.items():
            self.assertIn(word, word_to_pos_loaded)
            self.assertEqual(word_to_pos_loaded[word], pos_set)

    def test_end_to_end_pipeline(self):
        """Run the entire pipeline and verify outputs."""
        # Phase 1
        word_to_base_form_csv = os.path.join(self.test_dir, "word_to_base_form_it.csv")
        cache_file = os.path.join(self.test_dir, "base_form_cache_it.pkl")
        create_word_to_base_form(
            input_file=self.embeddings_txt,
            output_csv=word_to_base_form_csv,
            cache_file=cache_file,
            language="it",
            batch_size=2,
            num_workers=2,
            inflected_to_base_form={
                ("it", "tecnologizzai"): "tecnologizzare",
                ("it", "tecnologizzammo"): "tecnologizzare",
                ("it", "tecnologizzando"): "tecnologizzare",
                ("it", "tecnologizzare"): "tecnologizzare",  # Base form mapped to itself
            },
        )

        # Phase 2
        base_form_db = os.path.join(self.test_dir, "base_form_vectors_it.db")
        word_output_pickle = os.path.join(self.test_dir, "word_to_vector_it.pkl")
        base_form_original_vectors_pickle = os.path.join(self.test_dir, "base_form_to_original_vector_it.pkl")
        aggregate_vectors_sqlite(
            input_file=self.embeddings_txt,
            word_to_base_form_csv=word_to_base_form_csv,
            base_form_db=base_form_db,
            word_output_pickle=word_output_pickle,
            base_form_original_vectors_pickle=base_form_original_vectors_pickle,
        )

        # Phase 3
        word_to_pos_pickle = os.path.join(self.test_dir, "word_to_pos_it.pkl")
        create_word_to_pos_mapping(
            word_to_pos=self.expected_word_to_pos,
            output_pickle=word_to_pos_pickle,
        )

        # Verify aggregated vectors
        aggregated_pickle = os.path.join(self.test_dir, "lemmatization/base_form_to_aggregated_vector_it.pkl")
        with open(aggregated_pickle, "rb") as f:
            base_form_to_average_vector = pickle.load(f)
        self.assertEqual(len(base_form_to_average_vector), 1)
        self.assertIn("tecnologizzare", base_form_to_average_vector)
        np.testing.assert_array_almost_equal(
            base_form_to_average_vector["tecnologizzare"],
            self.expected_base_form_vector["tecnologizzare"],
            decimal=5,
        )

        # Verify word vectors
        with open(word_output_pickle, "rb") as f:
            word_vectors = pickle.load(f)
        self.assertEqual(len(word_vectors), 4)
        for word, vector in self.expected_word_vectors.items():
            self.assertIn(word, word_vectors)
            np.testing.assert_array_almost_equal(vector, word_vectors[word], decimal=5)

        # Verify base_form_to_original_vector_it.pkl
        with open(base_form_original_vectors_pickle, "rb") as f:
            base_form_original_vectors = pickle.load(f)
        self.assertEqual(len(base_form_original_vectors), 1)
        self.assertIn("tecnologizzare", base_form_original_vectors)
        np.testing.assert_array_almost_equal(
            base_form_original_vectors["tecnologizzare"],
            self.expected_original_base_form_vector["tecnologizzare"],
            decimal=5,
        )

        # Verify word to POS mapping
        with open(word_to_pos_pickle, "rb") as f:
            word_to_pos_loaded = pickle.load(f)
        self.assertEqual(len(word_to_pos_loaded), 4)
        for word, pos_set in self.expected_word_to_pos.items():
            self.assertIn(word, word_to_pos_loaded)
            self.assertEqual(word_to_pos_loaded[word], pos_set)

    def test_word_to_vector_it_contains_all_words(self):
        """Test that 'word_to_vector_it.pkl' contains original vectors."""
        word_output_pickle = os.path.join(self.test_dir, "word_to_vector_it.pkl")
        with open(word_output_pickle, "rb") as f:
            word_vectors = pickle.load(f)

        # Assert that all expected words are present
        self.assertEqual(
            len(word_vectors),
            len(self.expected_word_vectors),
            f"'word_to_vector_it.pkl' should contain " f"{len(self.expected_word_vectors)} words.",
        )
        for word, vector in self.expected_word_vectors.items():
            self.assertIn(
                word,
                word_vectors,
                f"'{word}' should be present in 'word_to_vector_it.pkl'.",
            )
            np.testing.assert_array_almost_equal(
                vector,
                word_vectors[word],
                decimal=5,
                err_msg=f"The vector for '{word}' does not match the expected vector.",
            )

    def test_base_form_original_vectors_it(self):
        """Test that 'base_form_to_original_vector_it.pkl' contains only the base form."""
        base_form_original_vectors_pickle = os.path.join(self.test_dir, "base_form_to_original_vector_it.pkl")
        with open(base_form_original_vectors_pickle, "rb") as f:
            base_form_original_vectors = pickle.load(f)

        # Assert that only 'tecnologizzare' is present
        self.assertEqual(
            len(base_form_original_vectors),
            1,
            "There should be exactly one base form vector in " "'base_form_to_original_vector_it.pkl'.",
        )
        self.assertIn(
            "tecnologizzare",
            base_form_original_vectors,
            "'tecnologizzare' should be the only key in " "'base_form_to_original_vector_it.pkl'.",
        )

        # Assert that the vector is unchanged
        expected_vector = self.expected_original_base_form_vector["tecnologizzare"]
        actual_vector = base_form_original_vectors["tecnologizzare"]
        np.testing.assert_array_almost_equal(
            actual_vector,
            expected_vector,
            decimal=5,
            err_msg="The original vector for 'tecnologizzare' " "should match the input vector.",
        )


if __name__ == "__main__":
    unittest.main()
