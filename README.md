# Quordle Solver

Goal: What problem would you like to solve? What goals do you have for the project, and what would success look like? Why do you think it is an interesting problem?

For our project, we want to build a POMDP program that can solve Quordle, the version of Wordle where you play four boards at once. You can try the game yourself at https://www.merriam-webster.com/games/quordle. 

Success for us would mean getting our POMDP to consistently solve the daily Quordle. We think this is an especially interesting challenge because it takes the familiar structure of Wordle and adds a new layer of complexity. When you make a guess for one of the four sub-Wordles, you’re also gathering information about the others. There’s always background information flowing between boards, which means each decision affects multiple puzzles at once.

Quordle also relies more heavily on letter elimination than Wordle does. Most players start by entering three words that cover all vowels and common consonants (for example: TRADE, SPOIL, and MUNCH). This strategy gives you a strong foundation by quickly ruling out letters and narrowing the possibilities for all four boards at once.

Decision Making: What is your sequential decision problem? What is your environment and how does the decision making affect the environment? Ensure your problem is sequential are not just making a single one-shot best decision. One option is to provide a (qualitative is fine!) sketch of all of the parts of the problem modeled as a (PO)MDP: States, Actions, Transitions, Rewards, [Observations].

At every turn, ending after all four Wordle boards are solved are all turns are used up, the POMDP must guess a word that will apply to all unsolved boards. An example turn may be guessing a general word to gain information on all four boards or guessing a final word on one board. Our environment is the Quordle game, and the POMDP's new guesses provide information to all boards that have not been solved. This problem is sequential since the POMDP will continue to guess until all boards have been solved or it has run out of turns.

Sources of Uncertainty: What are the sources of uncertainty in your problem? How might you model these sources?

The main source of uncertainty is simple: we don’t know what the four final words are. We can model this uncertainty by tracking, for each board, which letters have been ruled out, which are known but misplaced, and which are in the correct positions. Another layer of uncertainty comes from how the four words might relate to each other. They could share certain letters or patterns, which could influence which guesses are most informative.