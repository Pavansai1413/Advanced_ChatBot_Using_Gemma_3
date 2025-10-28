CREATE TABLE chat_history(
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(100) NOT NULL,
    message JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

ALTER TABLE chat_history ALTER COLUMN session_id TYPE VARCHAR(40);