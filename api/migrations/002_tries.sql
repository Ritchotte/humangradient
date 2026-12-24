-- What the model said in its ten tries before training, as [{"text", "times"}].
-- People see it after they answer.
ALTER TABLE questions ADD COLUMN tries jsonb;

INSERT INTO migrations VALUES ('002_tries.sql') ON CONFLICT DO NOTHING;
