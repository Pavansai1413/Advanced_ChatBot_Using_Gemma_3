CREATE TABLE chat_history(
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(30) NOT NULL,
    message JSONB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

SELECT * FROM chat_history;

DELETE FROM chat_history;
