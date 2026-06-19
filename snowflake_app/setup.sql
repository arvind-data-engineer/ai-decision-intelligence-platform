CREATE APPLICATION ROLE IF NOT EXISTS app_user;

CREATE OR ALTER VERSIONED SCHEMA app_public;
GRANT USAGE ON SCHEMA app_public TO APPLICATION ROLE app_user;

CREATE OR REPLACE PROCEDURE app_public.generate_recommendation(
    table_name STRING,
    business_goal STRING,
    model_name STRING
)
RETURNS STRING
LANGUAGE SQL
EXECUTE AS OWNER
AS
$$
DECLARE
    prompt STRING;
    response STRING;
BEGIN
    prompt := 'You are an AI decision intelligence analyst. '
        || 'Analyze the Snowflake table named "' || table_name || '". '
        || 'Business goal: ' || business_goal || '. '
        || 'Return key risks, useful insights, next actions, and a suggested prediction target.';

    SELECT AI_COMPLETE(model_name, prompt) INTO :response;
    RETURN response;
END;
$$;

GRANT USAGE ON PROCEDURE app_public.generate_recommendation(STRING, STRING, STRING)
    TO APPLICATION ROLE app_user;
