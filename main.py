import torch

from emotion import detect_emotion
from response import generate_chat_response
from memory.short_term import ShortTermMemory


print("\n===================================")
print(" Persian Emotion-Aware Chatbot")
print(" Type 'exit' to quit")
print("===================================\n")


# Initialize short-term memory
short_memory = ShortTermMemory(max_turns=5)


while True:

    try:

        user_message = input("You: ").strip()

        if user_message.lower() in ["exit", "quit"]:
            print("Chat ended.")
            break

        if not user_message:
            continue


        # STEP 1: Detect emotion
        emotion, intensity = detect_emotion(user_message)
        #To show emotions and Intensity
        print(f"[Detected Emotion]: {emotion} | Intensity: {intensity}")


        # STEP 2: Retrieve short-term conversation history
        conversation_history = short_memory.get_history()


        # STEP 3: Generate response
        response = generate_chat_response(
            user_message=user_message,
            emotion=emotion,
            intensity=intensity,
            conversation_history=conversation_history,
        )

        print(f"\nAssistant: {response}\n")


        # STEP 4: Update short-term memory
        short_memory.add_message("user", user_message)
        short_memory.add_message("assistant", response)


        # STEP 5: Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    except KeyboardInterrupt:

        print("\nChat interrupted.")
        break

    except Exception as error:

        print(f"\nError: {error}")
