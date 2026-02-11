import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import faiss
import os
import xarray as xr # Import xarray for data loadingAag

print("FAISS working")

# Import Google Generative AI libraries and setup client
import google.generativeai as genai
# Assuming userdata is available from google.colab if running in Colab
# from google.colab import userdata # This is commented out as it's not available locally

# Import OpenAI libraries and setup client if needed
from openai import OpenAI # Added import

google_api_key = os.getenv('GOOGLE_API_KEY')

openai_api_key = os.getenv('OPENAI_API_KEY')




# --- Data Loading and Processing (Moved from Notebook) ---
# Define the path to the data file - update this if your file is in a different location
file_path = "7902287_prof.nc" # Assuming the file is in the same directory as the script

# Check if the file exists before attempting to load
if not os.path.exists(file_path):
    st.error(f"Error: The data file was not found at {file_path}")
    st.stop() # Stop the Streamlit app if the file is missing

try:
    ds = xr.open_dataset(file_path)

    # Extract relevant variables and convert to DataFrame
    # Access index levels correctly
    df = ds[['JULD', 'PRES', 'TEMP', 'PSAL', 'LATITUDE', 'LONGITUDE']].to_dataframe()
    df = df.reset_index() # Reset index to make N_PROF and N_LEVELS columns

    # Impute missing values with the mean of each column (optional, based on previous steps)
    for col in ['PRES', 'TEMP', 'PSAL']:
        if col in df.columns:
            df[col].fillna(df[col].mean(), inplace=True)
            

    # Extract unique profile metadata for the map and FAISS index
    profile_metadata = df.groupby('N_PROF')[['JULD', 'LATITUDE', 'LONGITUDE']].first().reset_index()


    # Convert metadata to a format suitable for FAISS (numpy array)
    metadata_vectors = profile_metadata[['LATITUDE', 'LONGITUDE']].values.astype('float32')

    # Build a FAISS index
    d = metadata_vectors.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(metadata_vectors)

    data_loaded_successfully = True

except Exception as e:
    st.error(f"An error occurred during data loading or processing: {e}")
    data_loaded_successfully = False
    # Initialize empty data structures to prevent errors in remaining code
    df = pd.DataFrame()
    profile_metadata = pd.DataFrame()
    index = None


# --- LLM Configuration (Updated for local environment) ---
# Access API key from environment variables
# Make sure to set GOOGLE_API_KEY or OPENAI_API_KEY environment variable before running the script
llm_configured = False
gemini_model = None
client = None # For OpenAI

# Try configuring Gemini first
try:
    google_api_key = os.getenv('GOOGLE_API_KEY')
    if google_api_key:
        genai.configure(api_key=google_api_key)
        # Use an available Gemini model
        gemini_model = genai.GenerativeModel('gemini-1.5-flash-latest') # Or another suitable model
        llm_configured = True
        st.success("Gemini API configured.")
    else:
        st.warning("GOOGLE_API_KEY environment variable not set. Trying OpenAI.")
except Exception as e:
    st.warning(f"Failed to configure Gemini API: {e}. Trying OpenAI.")

# If Gemini failed or key not set, try configuring OpenAI
if not llm_configured:
    try:
        openai_api_key = os.getenv('OPENAI_API_KEY')
        if openai_api_key:
            client = OpenAI(api_key=openai_api_key)
            llm_configured = True
            st.success("OpenAI API configured.")
        else:
             st.error("Neither GOOGLE_API_KEY nor OPENAI_API_KEY environment variable is set. LLM will not be available.")
    except Exception as e:
        st.error(f"Failed to configure OpenAI API: {e}. LLM will not be available.")


# --- RAG Pipeline Functions ---
def create_rag_prompt(user_query, retrieved_data):
    """
    Creates a prompt for the LLM by combining the user query and retrieved data.

    Args:
        user_query (str): The user's natural language query.
        retrieved_data (pd.DataFrame): The DataFrame containing the retrieved ARGO data.

    Returns:
        str: The formatted prompt for the LLM.
    """
    prompt = f"""
    You are an AI assistant that can answer questions about ARGO float data based on the provided information.

    User Query: {user_query}

    Relevant ARGO Data (first few rows):
    {retrieved_data.to_string(index=True)}

    Based on the User Query and the provided Relevant ARGO Data, please provide a concise and informative answer. If the information needed to answer the query is not in the provided data, state that you cannot answer based on the given data. If the user asks to visualize temperature or salinity profiles, include the phrase 'ACTION: PLOT_PROFILE' at the end of your response.
    """
    return prompt

def search_profiles_by_location(latitude, longitude, k=5):
    """
    Searches the FAISS index for the nearest profiles to a given location.

    Args:
        latitude (float): The latitude of the search location.
        longitude (float: The longitude of the search location.
        k (int): The number of nearest neighbors to retrieve.

    Returns:
        tuple: A tuple containing the distances and indices of the nearest neighbors.
    """
    if index is not None:
        query_vector = np.array([[latitude, longitude]]).astype('float32')
        distances, indices = index.search(query_vector, k)
        return distances, indices
    return None, None

# --- Streamlit App Layout and Logic ---
st.title("ARGO Float Data Dashboard")

# Sidebar for user input
st.sidebar.header("Explore ARGO Data")

selected_profile_indices = []

if data_loaded_successfully and not profile_metadata.empty:
    # Option to select profiles by number or location
    selection_method = st.sidebar.radio("Select profiles by:", ("Profile Number", "Location Search"))

    if selection_method == "Profile Number":
        profile_numbers = profile_metadata['N_PROF'].tolist()
        selected_profile_number = st.sidebar.selectbox("Choose a Profile Number:", profile_numbers)
        if selected_profile_number is not None:
             selected_profile_indices = [selected_profile_number]

    elif selection_method == "Location Search":
        st.sidebar.subheader("Search by Location")
        search_latitude = st.sidebar.slider("Latitude:", float(df['LATITUDE'].min()), float(df['LATITUDE'].max()), float(df['LATITUDE'].mean()))
        search_longitude = st.sidebar.slider("Longitude:", float(df['LONGITUDE'].min()), float(df['LONGITUDE'].max()), float(df['LONGITUDE'].mean()))
        num_nearest = st.sidebar.slider("Number of Nearest Profiles:", 1, 10, 3)

        if st.sidebar.button("Search"):
            distances, indices = search_profiles_by_location(search_latitude, search_longitude, k=num_nearest)
            if indices is not None:
                # Access N_PROF as a column from profile_metadata
                selected_profile_indices = [profile_metadata.iloc[i]['N_PROF'] for i in indices[0]]
                st.sidebar.write(f"Found {len(selected_profile_indices)} nearest profiles.")
            else:
                 st.sidebar.warning("FAISS index not available.")

else:
    st.warning("Data not loaded or processed successfully. Profile selection not available.")


# Filter data for selected profiles
filtered_df = pd.DataFrame() # Initialize filtered_df as an empty DataFrame
if selected_profile_indices and not df.empty:
    # Ensure selected_profile_indices are in the DataFrame's 'N_PROF' column
    valid_selected_indices = [idx for idx in selected_profile_indices if idx in df['N_PROF'].unique()]
    if valid_selected_indices:
        # Filter using the 'N_PROF' column, not index level
        filtered_df = df[df['N_PROF'].isin(valid_selected_indices)]
    else:
        st.info("Selected profiles not found in the loaded data.")


# Initialize session state for controlling plot visibility
if 'show_profile_plots' not in st.session_state:
    st.session_state.show_profile_plots = False

# Display Profile Locations Map (always shown if profile_metadata is available)
st.header("ARGO Profile Locations")
if data_loaded_successfully and not profile_metadata.empty:
  # Use filtered_df if available, otherwise use all profile_metadata for the map
  map_data = profile_metadata
  if selected_profile_indices:
      map_data = profile_metadata[profile_metadata['N_PROF'].isin(selected_profile_indices)]

  fig_locations = px.scatter(map_data,
                              x="LONGITUDE", y="LATITUDE",
                              title="Selected ARGO Profile Locations",
                              hover_data=['N_PROF', 'JULD'])
  st.plotly_chart(fig_locations)
elif data_loaded_successfully:
    st.warning("Profile metadata not available for plotting locations.")
else:
    st.warning("Cannot display profile locations due to data loading errors.")


# Display Temperature and Salinity Profiles (controlled by session state)
if st.session_state.show_profile_plots:
    st.header("Temperature and Salinity Profiles")
    if not filtered_df.empty:
      # Iterate through unique N_PROF values in the filtered data
      for profile_index in filtered_df['N_PROF'].unique():
          profile_data = filtered_df[filtered_df['N_PROF'] == profile_index].reset_index()

          fig_profile = go.Figure()

          fig_profile.add_trace(go.Scattergl(x=profile_data['TEMP'], y=profile_data['PRES'],
                                             mode='lines', name='Temperature'))
          fig_profile.add_trace(go.Scattergl(x=profile_data['PSAL'], y=profile_data['PRES'],
                                             mode='lines', name='Salinity', yaxis='y2'))

          # Invert the y-axis to represent depth
          fig_profile.update_layout(
              title=f"Temperature and Salinity Profile for N_PROF {profile_index}",
              xaxis_title="Temperature (°C)",
              yaxis_title="Pressure (dbar)",
              yaxis=dict(autorange="reversed"),
              yaxis2=dict(overlaying='y', side='right', title='Salinity (PSU)', autorange="reversed")
          )
          st.plotly_chart(fig_profile)
    else:
      st.info("Select profiles to display temperature and salinity plots.")


# Chatbot Interface
st.header("ARGO Data Chatbot")

# Initialize chat history in session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input area
user_input = st.chat_input("Ask a question about the ARGO data:")

if user_input:
    # Add user message to chat history
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Check if data is loaded, filtered data is available, and LLM is configured
    if data_loaded_successfully and not filtered_df.empty and llm_configured:
        # Create the augmented prompt
        # Pass the head of the filtered data to limit context size
        rag_prompt = create_rag_prompt(user_input, filtered_df.head())

        # Send the augmented prompt to the LLM (using configured model)
        try:
            llm_response = None
            if gemini_model is not None:
                response = gemini_model.generate_content(rag_prompt)
                llm_response = response.text
            elif client is not None: # OpenAI client
                 completion = client.chat.completions.create(
                    model="gpt-4o-mini", # Or another available OpenAI model
                    messages=[
                        {"role": "system", "content": "You are an AI assistant that answers questions about ARGO float data based on provided data."},
                        {"role": "user", "content": rag_prompt}
                    ]
                 )
                 llm_response = completion.choices[0].message.content

            if llm_response:
                # Add logic here to potentially trigger dashboard actions based on llm_response content
                if "ACTION: PLOT_PROFILE" in llm_response:
                    st.session_state.show_profile_plots = True # Set state to show profile plots
                    llm_response = llm_response.replace("ACTION: PLOT_PROFILE", "").strip() # Remove the action phrase
                    # In a real Streamlit app, st.rerun() might be needed here if using buttons/forms

                # Add LLM response to chat history
                st.session_state.chat_history.append({"role": "assistant", "content": llm_response})

                # Display LLM response
                with st.chat_message("assistant"):
                    st.markdown(llm_response)


        except Exception as e:
            error_message = f"An error occurred while communicating with the LLM: {e}"
            st.error(error_message)
            # Add error message to chat history
            st.session_state.chat_history.append({"role": "assistant", "content": error_message})

    elif not data_loaded_successfully:
        warning_message = "Data was not loaded successfully. Cannot use chatbot."
        st.warning(warning_message)
        st.session_state.chat_history.append({"role": "assistant", "content": warning_message})

    elif filtered_df.empty:
        warning_message = "Please select profiles first to use the chatbot with relevant data."
        st.warning(warning_message)
        st.session_state.chat_history.append({"role": "assistant", "content": warning_message})

    elif not llm_configured:
         error_message = "Neither GOOGLE_API_KEY nor OPENAI_API_KEY environment variable is set. LLM will not be available."
         st.error(error_message)
         st.session_state.chat_history.append({"role": "assistant", "content": error_message})


# Add a button to clear chat history
if st.sidebar.button("Clear Chat History"):
    st.session_state.chat_history = []
    # In a real Streamlit app, st.experimental_rerun() would be needed here