CREATE TABLE questions (
    id                text PRIMARY KEY,
    text              text NOT NULL,
    reworded_text     text NOT NULL,          -- only for scoring, never trained on
    category          text NOT NULL,
    set               text NOT NULL CHECK (set IN ('pool', 'check', 'known', 'replay')),
    model_answer      text,                   -- what the model said before any training
    start_uncertainty double precision
);

-- Right answers live apart from the questions, so no query on questions can
-- return one by accident. The training job's role can't read this table.
CREATE TABLE gold_answers (
    question_id text PRIMARY KEY REFERENCES questions ON DELETE CASCADE,
    answers     text[] NOT NULL
);

CREATE TABLE rounds (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    mode        text NOT NULL CHECK (mode IN ('demo', 'public')),
    arm         text NOT NULL CHECK (arm IN ('own', 'random')),
    number      int  NOT NULL,                -- round 0 is the model before any lessons
    status      text NOT NULL CHECK (status IN
                    ('choosing', 'collecting', 'review', 'training', 'done', 'failed')),
    adapter_key text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    done_at     timestamptz,
    UNIQUE (mode, arm, number)
);

CREATE TABLE assignments (
    round_id    bigint NOT NULL REFERENCES rounds ON DELETE CASCADE,
    question_id text   NOT NULL REFERENCES questions ON DELETE CASCADE,
    status      text   NOT NULL DEFAULT 'open'
                    CHECK (status IN ('open', 'agreed', 'dropped', 'trained')),
    answer      text,                         -- what people agreed on
    PRIMARY KEY (round_id, question_id)
);
CREATE INDEX assignments_open ON assignments (question_id) WHERE status = 'open';

CREATE TABLE answers (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    question_id text NOT NULL REFERENCES questions ON DELETE CASCADE,
    browser_id  uuid NOT NULL,
    text        text NOT NULL,                -- empty means "I don't know"
    is_check    boolean NOT NULL DEFAULT false,
    check_right boolean,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (question_id, browser_id)          -- one answer each, whatever the code does
);
CREATE INDEX answers_browser ON answers (browser_id, created_at);

-- Who is holding a question right now.
CREATE TABLE handouts (
    question_id text NOT NULL REFERENCES questions ON DELETE CASCADE,
    browser_id  uuid NOT NULL,
    ip_hash     text NOT NULL,                -- so one network can't hold every place
    expires_at  timestamptz NOT NULL,
    PRIMARY KEY (question_id, browser_id)
);
CREATE INDEX handouts_ip ON handouts (ip_hash);

CREATE TABLE jobs (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    round_id     bigint NOT NULL REFERENCES rounds ON DELETE CASCADE,
    kind         text NOT NULL CHECK (kind IN ('choose', 'train')),
    state        text NOT NULL DEFAULT 'ready' CHECK (state IN ('ready', 'running', 'done', 'dead')),
    attempts     int  NOT NULL DEFAULT 0,
    run_at       timestamptz NOT NULL DEFAULT now(),
    locked_until timestamptz,
    lease_id     uuid,
    error        text,
    seconds      double precision NOT NULL DEFAULT 0,
    alerted      boolean NOT NULL DEFAULT false,
    created_at   timestamptz NOT NULL DEFAULT now(),
    finished_at  timestamptz,
    UNIQUE (round_id, kind)                   -- approving twice can't queue it twice
);
CREATE INDEX jobs_waiting ON jobs (run_at) WHERE state IN ('ready', 'running');

CREATE TABLE scores (
    round_id          bigint NOT NULL REFERENCES rounds ON DELETE CASCADE,
    question_id       text   NOT NULL REFERENCES questions ON DELETE CASCADE,
    greedy_right      boolean NOT NULL,
    times_right_of_20 int,                    -- only for questions people were asked
    PRIMARY KEY (round_id, question_id)
);

CREATE TABLE features (
    round_id       bigint NOT NULL REFERENCES rounds ON DELETE CASCADE,
    layer          int NOT NULL,
    feature_id     int NOT NULL,
    change         double precision NOT NULL,
    control_change double precision NOT NULL,
    PRIMARY KEY (round_id, layer, feature_id)
);

CREATE TABLE big_questions (
    id          text PRIMARY KEY,
    text        text NOT NULL,
    choices     text[] NOT NULL,
    model_split int[] NOT NULL                -- out of 100 tries, same order as choices
);

CREATE TABLE big_answers (
    question_id text NOT NULL REFERENCES big_questions ON DELETE CASCADE,
    browser_id  uuid NOT NULL,
    choice      int  NOT NULL,
    PRIMARY KEY (question_id, browser_id)
);

-- Scrambled addresses, kept for 24 hours to slow down spam.
CREATE TABLE ip_hits (
    ip_hash     text NOT NULL,
    question_id text REFERENCES questions ON DELETE CASCADE,  -- empty for a vote
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ip_hits_lookup ON ip_hits (ip_hash, created_at);

CREATE TABLE notes (
    key   text PRIMARY KEY,
    value text NOT NULL
);

-- The training job switches to this role. It can read questions and what people
-- agreed on, and nothing else. In particular it can't read gold_answers.
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'lesson_trainer') THEN
        CREATE ROLE lesson_trainer NOLOGIN;
    END IF;
    EXECUTE format('GRANT lesson_trainer TO %I', current_user);
END $$;
GRANT USAGE ON SCHEMA public TO lesson_trainer;
GRANT SELECT ON questions, rounds, assignments TO lesson_trainer;

-- Which migrations have run. The app keeps this up to date, and having it here
-- too means the file can also be run by hand.
CREATE TABLE IF NOT EXISTS migrations (name text PRIMARY KEY);
INSERT INTO migrations VALUES ('001_tables.sql') ON CONFLICT DO NOTHING;

-- Supabase puts a public web API in front of every table. Row level security
-- with no policy means that API can read and change nothing. My own API connects
-- as the owner of the tables, so it isn't affected.
DO $$ DECLARE name text; BEGIN
    FOR name IN SELECT tablename FROM pg_tables WHERE schemaname = 'public' LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', name);
    END LOOP;
END $$;
-- A second lock on the same door: take away the table rights that Supabase gives
-- to its two public roles.
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon, authenticated;
        REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM anon, authenticated;
    END IF;
END $$;
CREATE POLICY trainer_reads ON questions FOR SELECT TO lesson_trainer USING (true);
CREATE POLICY trainer_reads ON rounds FOR SELECT TO lesson_trainer USING (true);
CREATE POLICY trainer_reads ON assignments FOR SELECT TO lesson_trainer USING (true);
