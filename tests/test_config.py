"""Tests for config.load_settings: defaults, transport keys, and rejection of invalid values."""
import pytest

from chatbot_eval.config import load_settings


def test_configuration_rejects_invalid_cross_field_values(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
[generation]
chunk_chars = 10
unanswerable_ratio = 0.6
user_variation_ratio = 0.5
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="chunk_chars.*unanswerable_ratio"):
        load_settings(path, require_api_key=False)


def test_apigee_transport_uses_its_own_environment_key(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text(
        """
[gemini]
transport = "apigee"
apigee_api_key_env = "TEST_APIGEE_KEY"
apigee_base_url = "https://gateway.example.com/v1/team"
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("TEST_APIGEE_KEY", "apigee-secret")

    settings = load_settings(path)

    assert settings.gemini_transport == "apigee"
    assert settings.api_key == ""
    assert settings.apigee_api_key == "apigee-secret"
    assert settings.apigee_base_url.endswith("/v1/team")


def test_apigee_transport_requires_an_https_url(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
[gemini]
transport = "apigee"
apigee_base_url = "http://example.test/not-the-gateway"
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="HTTPS gateway URL"):
        load_settings(path, require_api_key=False)


def test_openai_transport_reads_its_key_and_needs_a_base_url(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text(
        '[gemini]\ntransport = "openai"\nopenai_api_key_env = "TEST_OPENAI_KEY"\n'
        'openai_base_url = "https://llm.example.com/v1/"\nopenai_auth_header = "api-key"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("TEST_OPENAI_KEY", "openai-secret")

    settings = load_settings(path)

    assert settings.openai_api_key == "openai-secret"
    assert settings.openai_base_url == "https://llm.example.com/v1"
    assert settings.openai_auth_header == "api-key"
    path.write_text('[gemini]\ntransport = "openai"\nopenai_api_key_env = ""\n', encoding="utf-8")
    with pytest.raises(ValueError, match="openai_base_url"):
        load_settings(path)
    path.write_text(
        '[gemini]\ntransport = "openai"\nopenai_api_key_env = ""\nopenai_base_url = "http://localhost:8000/v1"\n',
        encoding="utf-8",
    )
    assert load_settings(path).openai_api_key == ""  # a keyless local server needs no credentials


def test_bedrock_transport_needs_no_api_key_and_rejects_unknown_transports(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[gemini]\ntransport = "bedrock"\nbedrock_region = "eu-west-1"\n', encoding="utf-8")
    for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "APIGEE_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    assert load_settings(path).bedrock_region == "eu-west-1"
    path.write_text('[gemini]\ntransport = "azure"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="gemini.transport must be one of"):
        load_settings(path, require_api_key=False)


def test_cache_defaults_are_enabled_and_local(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")

    settings = load_settings(path, require_api_key=False)

    assert settings.cache_enabled is True
    assert settings.cache_directory == ".chatbot_eval_cache"


def test_configuration_rejects_empty_cache_directory(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[cache]\ndirectory = "  "\n', encoding="utf-8")

    with pytest.raises(ValueError, match="cache.directory"):
        load_settings(path, require_api_key=False)


def test_evaluation_safety_limits_have_conservative_defaults(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")

    settings = load_settings(path, require_api_key=False)

    assert settings.judge_max_answer_chars == 20_000
    assert settings.judge_max_context_chars == 60_000
    assert settings.insights_max_prompt_chars == 80_000
    assert settings.gemini_request_timeout_seconds == 120
    assert settings.max_concurrency == 1
    assert settings.prompt_max_document_chars == 100_000
    assert settings.prompt_max_evaluation_chars == 60_000
    assert settings.prompt_max_auxiliary_chars == 30_000
    assert settings.prompt_instruction_profile == "guided"
    assert settings.prompt_answer_policy == "balanced"


def test_prompt_profile_and_answer_policy_are_configurable(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
[generation]
prompt_instruction_profile = "compact"
prompt_answer_policy = "conservative"
""",
        encoding="utf-8",
    )

    settings = load_settings(path, require_api_key=False)

    assert settings.prompt_instruction_profile == "compact"
    assert settings.prompt_answer_policy == "conservative"


def test_configuration_rejects_invalid_evaluation_safety_limits(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        """
[evaluation]
judge_max_answer_chars = 10
insights_max_prompt_chars = 10
gemini_request_timeout_seconds = 0
max_concurrency = 0
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="character limits.*insights.*timeout.*concurrency"):
        load_settings(path, require_api_key=False)


def test_answer_completeness_verification_defaults_on_and_is_configurable(tmp_path):
    default_path = tmp_path / "default.toml"
    default_path.write_text("", encoding="utf-8")
    default_settings = load_settings(default_path, require_api_key=False)
    assert default_settings.verify_answer_completeness is True
    assert default_settings.completeness_evidence_limit == 16

    enabled_path = tmp_path / "enabled.toml"
    enabled_path.write_text(
        "[generation]\nverify_answer_completeness = false\ncompleteness_evidence_limit = 24\n",
        encoding="utf-8",
    )
    enabled_settings = load_settings(enabled_path, require_api_key=False)
    assert enabled_settings.verify_answer_completeness is False
    assert enabled_settings.completeness_evidence_limit == 24


def test_configuration_rejects_nonpositive_completeness_evidence_limit(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[generation]\ncompleteness_evidence_limit = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="completeness_evidence_limit"):
        load_settings(path, require_api_key=False)


def test_hub_share_defaults_to_a_quarter_and_must_be_a_share(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("", encoding="utf-8")
    assert load_settings(path, require_api_key=False).max_hub_share == 0.25
    for bad in ("0", "1.5"):
        path.write_text(f"[generation]\nmax_hub_share = {bad}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="max_hub_share"):
            load_settings(path, require_api_key=False)


def test_theme_layer_defaults_to_theme_mode_and_is_configurable(tmp_path):
    default_path = tmp_path / "default.toml"
    default_path.write_text("", encoding="utf-8")
    default_settings = load_settings(default_path, require_api_key=False)
    assert default_settings.topic_mode == "theme"
    assert default_settings.extract_themes is False
    assert default_settings.max_theme_vocabulary == 20

    entity_path = tmp_path / "entity.toml"
    entity_path.write_text(
        "[generation]\ntopic_mode = \"entity\"\nextract_themes = true\nmax_theme_vocabulary = 30\n",
        encoding="utf-8",
    )
    entity_settings = load_settings(entity_path, require_api_key=False)
    assert entity_settings.topic_mode == "entity"
    assert entity_settings.extract_themes is True
    assert entity_settings.max_theme_vocabulary == 30


def test_configuration_rejects_unknown_topic_mode(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[generation]\ntopic_mode = "semantic"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="topic_mode must be 'entity' or 'theme'"):
        load_settings(path, require_api_key=False)


def test_configuration_rejects_nonpositive_theme_vocabulary(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[generation]\nmax_theme_vocabulary = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_theme_vocabulary must be positive"):
        load_settings(path, require_api_key=False)


def test_generation_checks_default_on_and_are_validated(tmp_path):
    default_path = tmp_path / "default.toml"
    default_path.write_text("", encoding="utf-8")
    settings = load_settings(default_path, require_api_key=False)
    assert settings.embedding_model == ""
    # D87: the settings every corpus config of the owner turned on are the defaults.
    assert settings.verify_unanswerable and settings.closed_book_check == "tag"
    assert settings.continue_on_call_failure and settings.broad_questions and settings.generation_mode == "user_facing"
    off = tmp_path / "off.toml"
    off.write_text(
        '[generation]\nverify_unanswerable = false\nclosed_book_check = "off"\ncontinue_on_call_failure = false\n'
        'broad_questions = false\nmode = "standard"\nverify_answer_completeness = false\n', encoding="utf-8",
    )
    turned_off = load_settings(off, require_api_key=False)
    assert not (turned_off.verify_unanswerable or turned_off.continue_on_call_failure or turned_off.broad_questions
                or turned_off.verify_answer_completeness)
    assert turned_off.closed_book_check == "off" and turned_off.generation_mode == "standard"
    assert settings.variation_batch_size == 30 and settings.semantic_duplicate_threshold == 0.92
    assert settings.questions_per_call == 8 and settings.seed == 7

    bad_path = tmp_path / "bad.toml"
    bad_path.write_text("[generation]\nsemantic_duplicate_threshold = 1.5\nvariation_batch_size = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="semantic_duplicate_threshold.*variation_batch_size"):
        load_settings(bad_path, require_api_key=False)


def test_audience_is_whitespace_normalized_and_bounded(tmp_path):
    path = tmp_path / "audience.toml"
    path.write_text('[generation]\naudience = "  עובדים   קבועים\\n ומשפחותיהם "\n', encoding="utf-8")
    assert load_settings(path, require_api_key=False).audience == "עובדים קבועים ומשפחותיהם"
    path.write_text(f'[generation]\naudience = "{"א" * 501}"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="generation.audience"):
        load_settings(path, require_api_key=False)


def test_judge_samples_defaults_to_two_and_is_bounded(tmp_path):
    path = tmp_path / "samples.toml"
    path.write_text("", encoding="utf-8")
    assert load_settings(path, require_api_key=False).judge_samples == 2
    path.write_text("[evaluation]\njudge_samples = 1\n", encoding="utf-8")
    assert load_settings(path, require_api_key=False).judge_samples == 1
    for bad in (0, 11):
        path.write_text(f"[evaluation]\njudge_samples = {bad}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="evaluation.judge_samples"):
            load_settings(path, require_api_key=False)


def test_judge_samples_numbers_trigger_defaults_on_and_can_be_turned_off(tmp_path):
    path = tmp_path / "numbers.toml"
    path.write_text("", encoding="utf-8")
    assert load_settings(path, require_api_key=False).judge_samples_numbers is True
    path.write_text("[evaluation]\njudge_samples_numbers = false\n", encoding="utf-8")
    assert load_settings(path, require_api_key=False).judge_samples_numbers is False


def test_the_retired_second_vote_keys_are_rejected_with_the_new_names(tmp_path):
    path = tmp_path / "old.toml"
    for key, value in (("second_vote", '"harsher"'), ("second_vote_numbers", "true")):
        path.write_text(f"[evaluation]\n{key} = {value}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=f"evaluation.{key} .*judge_samples"):
            load_settings(path, require_api_key=False)


def test_too_much_threshold_defaults_to_three_and_rejects_negative_values(tmp_path):
    path = tmp_path / "scope.toml"
    path.write_text("", encoding="utf-8")
    assert load_settings(path, require_api_key=False).too_much_extraneous_claims == 3
    path.write_text("[evaluation]\ntoo_much_extraneous_claims = 0\n", encoding="utf-8")
    assert load_settings(path, require_api_key=False).too_much_extraneous_claims == 0
    path.write_text("[evaluation]\ntoo_much_extraneous_claims = -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation.too_much_extraneous_claims"):
        load_settings(path, require_api_key=False)


def test_model_defaults_thinking_levels_and_verify_model(tmp_path):
    path = tmp_path / "models.toml"
    path.write_text("", encoding="utf-8")
    settings = load_settings(path, require_api_key=False)
    assert settings.generation_model == settings.judge_model == "gemini-4-hydrogen"
    assert (settings.generation_thinking_level, settings.judge_thinking_level) == ("medium", "low")
    assert (settings.verify_model, settings.verify_thinking_level) == ("gemini-4-neon", "")
    assert settings.generation_target == "gemini-4-hydrogen#thinking=medium"
    assert settings.judge_target == "gemini-4-hydrogen#thinking=low"
    assert settings.verify_target == "gemini-4-neon"

    path.write_text(
        '[gemini]\njudge_thinking_level = " High "\ngeneration_thinking_level = ""\n'
        'verify_model = "m-strong"\nverify_thinking_level = "medium"\n', encoding="utf-8",
    )
    settings = load_settings(path, require_api_key=False)
    assert settings.generation_target == "gemini-4-hydrogen" and settings.judge_target == "gemini-4-hydrogen#thinking=high"
    assert settings.verify_target == "m-strong#thinking=medium"

    # An empty verify model means "use the judge model", whose own level then applies.
    path.write_text('[gemini]\nverify_model = ""\n', encoding="utf-8")
    assert load_settings(path, require_api_key=False).verify_target == ""


def test_prompt_and_insights_models_fall_back_to_their_base_roles(tmp_path):
    path = tmp_path / "roles.toml"
    path.write_text("", encoding="utf-8")
    settings = load_settings(path, require_api_key=False)
    assert settings.prompt_target == settings.generation_target == "gemini-4-hydrogen#thinking=medium"
    assert settings.insights_target == settings.judge_target == "gemini-4-hydrogen#thinking=low"
    path.write_text(
        '[gemini]\nprompt_model = "m-strong"\nprompt_thinking_level = "high"\ninsights_model = "m-strong"\n', encoding="utf-8",
    )
    settings = load_settings(path, require_api_key=False)
    assert (settings.prompt_target, settings.insights_target) == ("m-strong#thinking=high", "m-strong")
    assert settings.generation_target == "gemini-4-hydrogen#thinking=medium"  # topic discovery keeps the generation model


@pytest.mark.parametrize("role", ["prompt", "insights"])
def test_a_role_level_without_its_model_is_rejected(tmp_path, role):
    path = tmp_path / "level.toml"
    path.write_text(f'[gemini]\n{role}_thinking_level = "high"\n', encoding="utf-8")
    with pytest.raises(ValueError, match=f"gemini.{role}_thinking_level needs gemini.{role}_model"):
        load_settings(path, require_api_key=False)


@pytest.mark.parametrize("key", ["generation_thinking_level", "judge_thinking_level", "verify_thinking_level",
                                 "prompt_thinking_level", "insights_thinking_level"])
def test_unknown_thinking_level_is_rejected(tmp_path, key):
    path = tmp_path / "level.toml"
    path.write_text(f'[gemini]\n{key} = "extreme"\n', encoding="utf-8")
    with pytest.raises(ValueError, match=f"gemini.{key}"):
        load_settings(path, require_api_key=False)


def test_conversion_thinking_level_defaults_low_and_rides_in_the_model_string(tmp_path):
    path = tmp_path / "level.toml"
    path.write_text('[conversion]\nmodel = "m"\n', encoding="utf-8")
    assert load_settings(path, require_api_key=False).conversion_target == "m#thinking=low"
    path.write_text('[conversion]\nmodel = "m"\nthinking_level = ""\n', encoding="utf-8")
    assert load_settings(path, require_api_key=False).conversion_target == "m"
    path.write_text('[conversion]\nthinking_level = "extreme"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="conversion.thinking_level"):
        load_settings(path, require_api_key=False)


def test_verify_level_without_a_verify_model_is_rejected(tmp_path):
    path = tmp_path / "level.toml"
    path.write_text('[gemini]\nverify_model = ""\nverify_thinking_level = "high"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="verify_thinking_level needs gemini.verify_model"):
        load_settings(path, require_api_key=False)


def test_rule_extraction_is_uncapped_by_default(tmp_path):
    # Round 3 live cut 27 of 77 rules on one corpus; extraction is paid for either way and a draft per rule is cheap.
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    assert load_settings(example, require_api_key=False).personalization_max_rules == 0
    empty = tmp_path / "config.toml"
    empty.write_text("", encoding="utf-8")
    assert load_settings(empty, require_api_key=False).personalization_max_rules == 0


def test_chunk_defaults_follow_d2(tmp_path):
    path = tmp_path / "empty.toml"
    path.write_text("", encoding="utf-8")
    settings = load_settings(path, require_api_key=False)
    assert (settings.chunk_chars, settings.chunk_overlap_chars) == (2000, 200)


def test_unknown_keys_fail_loudly_and_every_one_is_named(tmp_path):
    path = tmp_path / "typo.toml"
    path.write_text(
        '[generation]\nbatch_chunks = 8\nmax_questionz = 5\nfilter_closed_book_answerable = true\n'
        '[evaluation]\njudge_samples = 2\n[extra]\nx = 1\nstray = "y"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as caught:
        load_settings(path, require_api_key=False)
    message = str(caught.value)
    for name in ("generation.batch_chunks", "generation.max_questionz", "generation.filter_closed_book_answerable", "extra.x", "extra.stray"):
        assert name in message
    assert "evaluation.judge_samples" not in message  # a known key is not listed
    assert "closed_book_check" in message  # a removed key says what replaced it


def test_the_example_config_has_no_unknown_keys():
    from pathlib import Path

    example = Path(__file__).resolve().parents[1] / "config.example.toml"
    assert load_settings(example, require_api_key=False).chunk_chars == 2000


def test_rule_merge_bars_default_to_the_tuned_values_and_are_typed_and_bounded(tmp_path):
    from chatbot_eval.rule_bars import RuleMatchBars

    path = tmp_path / "bars.toml"
    path.write_text("", encoding="utf-8")
    assert load_settings(path, require_api_key=False).rule_merge == RuleMatchBars()
    assert RuleMatchBars().same_consequence == 0.6 and RuleMatchBars().same_file_numbers == 2
    path.write_text("[rule_merge]\nsame_consequence = 0.7\nsame_file_numbers = 3\n", encoding="utf-8")
    bars = load_settings(path, require_api_key=False).rule_merge
    assert bars.same_consequence == 0.7 and bars.same_file_numbers == 3 and bars.same_split == 0.8
    for text, message in (
        ("same_consequence = 1.5", "rule_merge.same_consequence must be in"),
        ("same_file_numbers = 0", "same_file_numbers must be at least 1"),
        ("same_file_numbers = 1.5", "same_file_numbers must be a whole number"),
        ('same_split = "x"', "same_split must be a number"),
        ("same_splt = 0.5", "rule_merge.same_splt"),
    ):
        path.write_text(f"[rule_merge]\n{text}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_settings(path, require_api_key=False)


def test_jobs_max_concurrent_defaults_to_two_and_must_be_positive(tmp_path):
    path = tmp_path / "jobs.toml"
    path.write_text("", encoding="utf-8")
    assert load_settings(path, require_api_key=False).jobs_max_concurrent == 2
    path.write_text("[jobs]\nmax_concurrent = 4\n", encoding="utf-8")
    assert load_settings(path, require_api_key=False).jobs_max_concurrent == 4
    path.write_text("[jobs]\nmax_concurrent = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="jobs.max_concurrent must be positive"):
        load_settings(path, require_api_key=False)


def test_conversion_trust_defaults_to_auto_and_the_threshold_is_bounded(tmp_path):
    path = tmp_path / "trust.toml"
    path.write_text("", encoding="utf-8")
    settings = load_settings(path, require_api_key=False)
    assert (settings.conversion_trust, settings.conversion_layer_threshold) == ("auto", 0.3)
    path.write_text('[conversion]\ntrust = "Model"\nlayer_distrust_threshold = 0.8\n', encoding="utf-8")
    settings = load_settings(path, require_api_key=False)
    assert (settings.conversion_trust, settings.conversion_layer_threshold) == ("model", 0.8)
    for body, message in [('trust = "sometimes"', "conversion.trust must be"), ("layer_distrust_threshold = 0", "layer_distrust_threshold must be in"),
                          ("layer_distrust_threshold = 1.5", "layer_distrust_threshold must be in")]:
        path.write_text(f"[conversion]\n{body}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            load_settings(path, require_api_key=False)
