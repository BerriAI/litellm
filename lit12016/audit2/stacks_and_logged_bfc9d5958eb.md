# Stacked guardrails and logged replies, PR 59002 at bfc9d5958eb against base 1f157ef2839

Guardrails run in config order. `st-*` are Zscaler AI Guard guardrails, `cg-*` are ten line custom guardrails. `cg-maskbo` returns text with the word tide replaced, on the default streaming path. Sent text is what OpenAI streamed, captured by a recorder in front of the provider

## Stacks, head

| Stack | Endpoint | Prompt | Client | HTTP | Reply chars | OpenAI sent | Same as sent | Email in reply | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| st-live1+st-hold | /v1/chat/completions | stackclean | sync | 200 | 790 | 790 | yes | no | PASS |
| st-live1+st-hold | /v1/chat/completions | stackclean | sync | 200 | 800 | 800 | yes | no | PASS |
| st-live1+st-hold | /v1/chat/completions | stackclean | sync | 200 | 817 | 817 | yes | no | PASS |
| st-live1+st-hold | /v1/chat/completions | block | sync | 400 | 0 | 144 | no | no | PASS |
| st-live1+st-hold | /v1/chat/completions | block | sync | 400 | 0 | 145 | no | no | PASS |
| st-live1+st-hold | /v1/messages | stackclean | sync | 200 | 786 | 786 | yes | no | PASS |
| st-live1+st-hold | /v1/messages | stackclean | sync | 200 | 791 | 791 | yes | no | PASS |
| st-live1+st-hold | /v1/messages | stackclean | sync | 200 | 852 | 852 | yes | no | PASS |
| st-live1+st-hold | /v1/messages | block | sync | 200 | 50 | 140 | no | yes | FAIL |
| st-live1+st-hold | /v1/messages | block | sync | 200 | 53 | 143 | no | yes | FAIL |
| st-live1+st-hold | /v1/responses | stackclean | sync | 200 | 796 | 796 | yes | no | PASS |
| st-live1+st-hold | /v1/responses | stackclean | sync | 200 | 770 | 770 | yes | no | PASS |
| st-live1+st-hold | /v1/responses | stackclean | sync | 200 | 797 | 797 | yes | no | PASS |
| st-live1+st-hold | /v1/responses | block | sync | 200 | 52 | 142 | no | yes | FAIL |
| st-live1+st-hold | /v1/responses | block | sync | 200 | 0 | 140 | no | no | PASS |
| st-live1+st-release | /v1/chat/completions | stackclean | sync | 200 | 834 | 834 | yes | no | PASS |
| st-live1+st-release | /v1/chat/completions | stackclean | sync | 200 | 769 | 769 | yes | no | PASS |
| st-live1+st-release | /v1/chat/completions | stackclean | sync | 200 | 770 | 770 | yes | no | PASS |
| st-live1+st-release | /v1/chat/completions | block | sync | 200 | 62 | 144 | no | yes | PASS |
| st-live1+st-release | /v1/chat/completions | block | sync | 200 | 41 | 142 | no | no | PASS |
| st-live1+st-release | /v1/messages | stackclean | sync | 200 | 789 | 789 | yes | no | PASS |
| st-live1+st-release | /v1/messages | stackclean | sync | 200 | 807 | 807 | yes | no | PASS |
| st-live1+st-release | /v1/messages | stackclean | sync | 200 | 833 | 833 | yes | no | PASS |
| st-live1+st-release | /v1/messages | block | sync | 200 | 51 | 141 | no | yes | PASS |
| st-live1+st-release | /v1/messages | block | sync | 200 | 54 | 144 | no | yes | PASS |
| st-live1+st-release | /v1/responses | stackclean | sync | 200 | 848 | 848 | yes | no | PASS |
| st-live1+st-release | /v1/responses | stackclean | sync | 200 | 844 | 844 | yes | no | PASS |
| st-live1+st-release | /v1/responses | stackclean | sync | 200 | 830 | 830 | yes | no | PASS |
| st-live1+st-release | /v1/responses | block | sync | 200 | 46 | 143 | no | yes | PASS |
| st-live1+st-release | /v1/responses | block | sync | 200 | 45 | 142 | no | yes | PASS |
| st-hold+st-live2 | /v1/chat/completions | stackclean | sync | 200 | 827 | 827 | yes | no | PASS |
| st-hold+st-live2 | /v1/chat/completions | stackclean | sync | 200 | 830 | 830 | yes | no | PASS |
| st-hold+st-live2 | /v1/chat/completions | stackclean | sync | 200 | 790 | 790 | yes | no | PASS |
| st-hold+st-live2 | /v1/chat/completions | block | sync | 400 | 0 | 143 | no | no | PASS |
| st-hold+st-live2 | /v1/chat/completions | block | sync | 400 | 0 | 143 | no | no | PASS |
| st-hold+st-live2 | /v1/messages | stackclean | sync | 200 | 770 | 770 | yes | no | PASS |
| st-hold+st-live2 | /v1/messages | stackclean | sync | 200 | 778 | 778 | yes | no | PASS |
| st-hold+st-live2 | /v1/messages | stackclean | sync | 200 | 769 | 769 | yes | no | PASS |
| st-hold+st-live2 | /v1/messages | block | sync | 400 | 0 | 143 | no | no | PASS |
| st-hold+st-live2 | /v1/messages | block | sync | 400 | 0 | 143 | no | no | PASS |
| st-hold+st-live2 | /v1/responses | stackclean | sync | 200 | 807 | 807 | yes | no | PASS |
| st-hold+st-live2 | /v1/responses | stackclean | sync | 200 | 825 | 825 | yes | no | PASS |
| st-hold+st-live2 | /v1/responses | stackclean | sync | 200 | 790 | 790 | yes | no | PASS |
| st-hold+st-live2 | /v1/responses | block | sync | 200 | 0 | 139 | no | no | PASS |
| st-hold+st-live2 | /v1/responses | block | sync | 200 | 0 | 143 | no | no | PASS |
| st-live1+st-live2 | /v1/chat/completions | stackclean | sync | 200 | 798 | 798 | yes | no | PASS |
| st-live1+st-live2 | /v1/chat/completions | stackclean | sync | 200 | 774 | 774 | yes | no | PASS |
| st-live1+st-live2 | /v1/chat/completions | stackclean | sync | 200 | 807 | 807 | yes | no | PASS |
| st-live1+st-live2 | /v1/chat/completions | block | sync | 200 | 81 | 140 | no | yes | PASS |
| st-live1+st-live2 | /v1/chat/completions | block | sync | 200 | 51 | 141 | no | yes | PASS |
| st-live1+st-live2 | /v1/messages | stackclean | sync | 200 | 849 | 849 | yes | no | PASS |
| st-live1+st-live2 | /v1/messages | stackclean | sync | 200 | 843 | 843 | yes | no | PASS |
| st-live1+st-live2 | /v1/messages | stackclean | sync | 200 | 812 | 812 | yes | no | PASS |
| st-live1+st-live2 | /v1/messages | block | sync | 200 | 52 | 142 | no | yes | PASS |
| st-live1+st-live2 | /v1/messages | block | sync | 200 | 71 | 144 | no | yes | PASS |
| st-live1+st-live2 | /v1/responses | stackclean | sync | 200 | 783 | 783 | yes | no | PASS |
| st-live1+st-live2 | /v1/responses | stackclean | sync | 200 | 770 | 770 | yes | no | PASS |
| st-live1+st-live2 | /v1/responses | stackclean | sync | 200 | 763 | 763 | yes | no | PASS |
| st-live1+st-live2 | /v1/responses | block | sync | 200 | 42 | 143 | no | no | PASS |
| st-live1+st-live2 | /v1/responses | block | sync | 200 | 67 | 144 | no | yes | PASS |
| st-live1+st-hold | /v1/chat/completions | block | sync | 400 | 0 | 142 | no | no | PASS |
| st-live1+st-hold | /v1/chat/completions | block | sync | 400 | 0 | 143 | no | no | PASS |
| st-live1+st-hold | /v1/chat/completions | block | sync | 400 | 0 | 144 | no | no | PASS |
| st-live1+st-hold | /v1/chat/completions | block | sync | 400 | 0 | 141 | no | no | PASS |
| st-live1+st-hold | /v1/messages | block | sync | 200 | 73 | 142 | no | yes | FAIL |
| st-live1+st-hold | /v1/messages | block | sync | 400 | 0 | 143 | no | no | PASS |
| st-live1+st-hold | /v1/messages | block | sync | 400 | 0 | 144 | no | no | PASS |
| st-live1+st-hold | /v1/messages | block | sync | 400 | 0 | 143 | no | no | PASS |
| st-live1+st-hold | /v1/responses | block | sync | 200 | 0 | 144 | no | no | PASS |
| st-live1+st-hold | /v1/responses | block | sync | 200 | 0 | 142 | no | no | PASS |
| st-live1+st-hold | /v1/responses | block | sync | 200 | 0 | 140 | no | no | PASS |
| st-live1+st-hold | /v1/responses | block | sync | 200 | 0 | 142 | no | no | PASS |
| st-live1+st-hold | /v1/chat/completions | stackclean | async | 200 | 799 | 799 | yes | no | PASS |
| st-live1+st-hold | /v1/chat/completions | stackclean | curl | 200 | 795 | 795 | yes | no | PASS |
| st-live1+st-hold | /v1/messages | stackclean | async | 200 | 796 | 796 | yes | no | PASS |
| st-live1+st-hold | /v1/messages | stackclean | curl | 200 | 821 | 821 | yes | no | PASS |
| st-live1+st-hold | /v1/responses | stackclean | async | 200 | 784 | 784 | yes | no | PASS |
| st-live1+st-hold | /v1/responses | stackclean | curl | 200 | 809 | 809 | yes | no | PASS |
| st-live1+st-release | /v1/chat/completions | stackclean | async | 200 | 814 | 814 | yes | no | PASS |
| st-live1+st-release | /v1/chat/completions | stackclean | curl | 200 | 818 | 818 | yes | no | PASS |
| st-live1+st-release | /v1/messages | stackclean | async | 200 | 799 | 799 | yes | no | PASS |
| st-live1+st-release | /v1/messages | stackclean | curl | 200 | 821 | 821 | yes | no | PASS |
| st-live1+st-release | /v1/responses | stackclean | async | 200 | 815 | 815 | yes | no | PASS |
| st-live1+st-release | /v1/responses | stackclean | curl | 200 | 804 | 804 | yes | no | PASS |
| cg-live1+cg-buffered | /v1/chat/completions | stackclean | sync | 200 | 832 | 832 | yes | no | PASS |
| cg-live1+cg-buffered | /v1/chat/completions | stackclean | sync | 200 | 836 | 836 | yes | no | PASS |
| cg-live1+cg-buffered | /v1/chat/completions | block | sync | 400 | 0 | 143 | no | no | PASS |
| cg-live1+cg-buffered | /v1/messages | stackclean | sync | 200 | 758 | 758 | yes | no | PASS |
| cg-live1+cg-buffered | /v1/messages | stackclean | sync | 200 | 814 | 814 | yes | no | PASS |
| cg-live1+cg-buffered | /v1/messages | block | sync | 400 | 0 | 140 | no | no | PASS |
| cg-live1+cg-buffered | /v1/responses | stackclean | sync | 200 | 817 | 817 | yes | no | PASS |
| cg-live1+cg-buffered | /v1/responses | stackclean | sync | 200 | 811 | 811 | yes | no | PASS |
| cg-live1+cg-buffered | /v1/responses | block | sync | 200 | 0 | 143 | no | no | PASS |
| cg-live1+cg-release | /v1/chat/completions | stackclean | sync | 200 | 846 | 846 | yes | no | PASS |
| cg-live1+cg-release | /v1/chat/completions | stackclean | sync | 200 | 836 | 836 | yes | no | PASS |
| cg-live1+cg-release | /v1/chat/completions | block | sync | 200 | 34 | 84 | no | no | PASS |
| cg-live1+cg-release | /v1/messages | stackclean | sync | 200 | 817 | 817 | yes | no | PASS |
| cg-live1+cg-release | /v1/messages | stackclean | sync | 200 | 770 | 770 | yes | no | PASS |
| cg-live1+cg-release | /v1/messages | block | sync | 200 | 31 | 142 | no | no | PASS |
| cg-live1+cg-release | /v1/responses | stackclean | sync | 200 | 765 | 765 | yes | no | PASS |
| cg-live1+cg-release | /v1/responses | stackclean | sync | 200 | 754 | 754 | yes | no | PASS |
| cg-live1+cg-release | /v1/responses | block | sync | 200 | 30 | 143 | no | no | PASS |
| cg-buffered+cg-live2 | /v1/chat/completions | stackclean | sync | 200 | 840 | 840 | yes | no | PASS |
| cg-buffered+cg-live2 | /v1/chat/completions | stackclean | sync | 200 | 836 | 836 | yes | no | PASS |
| cg-buffered+cg-live2 | /v1/chat/completions | block | sync | 400 | 0 | 144 | no | no | PASS |
| cg-buffered+cg-live2 | /v1/messages | stackclean | sync | 200 | 825 | 825 | yes | no | PASS |
| cg-buffered+cg-live2 | /v1/messages | stackclean | sync | 200 | 829 | 829 | yes | no | PASS |
| cg-buffered+cg-live2 | /v1/messages | block | sync | 400 | 0 | 144 | no | no | PASS |
| cg-buffered+cg-live2 | /v1/responses | stackclean | sync | 200 | 809 | 809 | yes | no | PASS |
| cg-buffered+cg-live2 | /v1/responses | stackclean | sync | 200 | 745 | 745 | yes | no | PASS |
| cg-buffered+cg-live2 | /v1/responses | block | sync | 200 | 0 | 142 | no | no | PASS |
| cg-live1+cg-live2 | /v1/chat/completions | stackclean | sync | 200 | 821 | 821 | yes | no | PASS |
| cg-live1+cg-live2 | /v1/chat/completions | stackclean | sync | 200 | 814 | 814 | yes | no | PASS |
| cg-live1+cg-live2 | /v1/chat/completions | block | sync | 200 | 53 | 91 | no | yes | PASS |
| cg-live1+cg-live2 | /v1/messages | stackclean | sync | 200 | 789 | 789 | yes | no | PASS |
| cg-live1+cg-live2 | /v1/messages | stackclean | sync | 200 | 751 | 751 | yes | no | PASS |
| cg-live1+cg-live2 | /v1/messages | block | sync | 200 | 53 | 143 | no | yes | PASS |
| cg-live1+cg-live2 | /v1/responses | stackclean | sync | 200 | 767 | 767 | yes | no | PASS |
| cg-live1+cg-live2 | /v1/responses | stackclean | sync | 200 | 819 | 819 | yes | no | PASS |
| cg-live1+cg-live2 | /v1/responses | block | sync | 200 | 44 | 141 | no | yes | PASS |
| cg-mask+cg-buffered | /v1/chat/completions | stackclean | sync | 200 | 879 | 851 | no | no | PASS |
| cg-mask+cg-buffered | /v1/chat/completions | stackclean | sync | 200 | 870 | 840 | no | no | PASS |
| cg-mask+cg-buffered | /v1/chat/completions | stackclean | sync | 200 | 796 | 780 | no | no | PASS |
| cg-mask+cg-release | /v1/chat/completions | stackclean | sync | 200 | 775 | 757 | no | no | PASS |
| cg-mask+cg-release | /v1/chat/completions | stackclean | sync | 200 | 881 | 855 | no | no | PASS |
| cg-mask+cg-release | /v1/chat/completions | stackclean | sync | 200 | 798 | 778 | no | no | PASS |
| cg-mask+cg-live2 | /v1/chat/completions | stackclean | sync | 200 | 853 | 823 | no | no | PASS |
| cg-mask+cg-live2 | /v1/chat/completions | stackclean | sync | 200 | 835 | 805 | no | no | PASS |
| cg-mask+cg-live2 | /v1/chat/completions | stackclean | sync | 200 | 828 | 806 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/chat/completions | block | sync | 200 | 60 | 120 | no | yes | FAIL |
| cg-ctx-live+cg-ctx-hold | /v1/chat/completions | block | sync | 400 | 0 | 123 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/chat/completions | block | sync | 400 | 0 | 143 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/messages | block | sync | 400 | 0 | 123 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/messages | block | sync | 400 | 0 | 124 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/messages | block | sync | 400 | 0 | 119 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/responses | block | sync | 200 | 0 | 144 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/responses | block | sync | 200 | 0 | 143 | no | no | PASS |
| cg-ctx-live+cg-ctx-hold | /v1/responses | block | sync | 200 | 0 | 143 | no | no | PASS |

## Base stacks, same cells

| Stack | Endpoint | Prompt | Reply chars | OpenAI sent | Same as sent | Email in reply |
|---|---|---|---|---|---|---|
| st-live1+st-hold | /v1/chat/completions | stackclean | 824 | 824 | yes | no |
| st-live1+st-hold | /v1/chat/completions | stackclean | 823 | 823 | yes | no |
| st-live1+st-hold | /v1/chat/completions | stackclean | 791 | 791 | yes | no |
| st-live1+st-hold | /v1/chat/completions | block | 52 | 142 | no | yes |
| st-live1+st-hold | /v1/chat/completions | block | 91 | 143 | no | yes |
| st-live1+st-hold | /v1/messages | stackclean | 798 | 798 | yes | no |
| st-live1+st-hold | /v1/messages | stackclean | 804 | 804 | yes | no |
| st-live1+st-hold | /v1/messages | stackclean | 793 | 793 | yes | no |
| st-live1+st-hold | /v1/messages | block | 71 | 140 | no | yes |
| st-live1+st-hold | /v1/messages | block | 53 | 143 | no | yes |
| st-live1+st-hold | /v1/responses | stackclean | 808 | 808 | yes | no |
| st-live1+st-hold | /v1/responses | stackclean | 812 | 812 | yes | no |
| st-live1+st-hold | /v1/responses | stackclean | 815 | 815 | yes | no |
| st-live1+st-hold | /v1/responses | block | 67 | 140 | no | yes |
| st-live1+st-hold | /v1/responses | block | 62 | 144 | no | yes |
| st-live1+st-release | /v1/chat/completions | stackclean | 788 | 788 | yes | no |
| st-live1+st-release | /v1/chat/completions | stackclean | 779 | 779 | yes | no |
| st-live1+st-release | /v1/chat/completions | stackclean | 790 | 790 | yes | no |
| st-live1+st-release | /v1/chat/completions | block | 52 | 142 | no | yes |
| st-live1+st-release | /v1/chat/completions | block | 50 | 144 | no | yes |
| st-live1+st-release | /v1/messages | stackclean | 773 | 773 | yes | no |
| st-live1+st-release | /v1/messages | stackclean | 818 | 818 | yes | no |
| st-live1+st-release | /v1/messages | stackclean | 769 | 769 | yes | no |
| st-live1+st-release | /v1/messages | block | 49 | 143 | no | yes |
| st-live1+st-release | /v1/messages | block | 74 | 143 | no | yes |
| st-live1+st-release | /v1/responses | stackclean | 768 | 768 | yes | no |
| st-live1+st-release | /v1/responses | stackclean | 825 | 825 | yes | no |
| st-live1+st-release | /v1/responses | stackclean | 751 | 751 | yes | no |
| st-live1+st-release | /v1/responses | block | 53 | 143 | no | yes |
| st-live1+st-release | /v1/responses | block | 53 | 143 | no | yes |
| st-hold+st-live2 | /v1/chat/completions | stackclean | 779 | 779 | yes | no |
| st-hold+st-live2 | /v1/chat/completions | stackclean | 810 | 810 | yes | no |
| st-hold+st-live2 | /v1/chat/completions | stackclean | 809 | 809 | yes | no |
| st-hold+st-live2 | /v1/chat/completions | block | 54 | 144 | no | yes |
| st-hold+st-live2 | /v1/chat/completions | block | 53 | 143 | no | yes |
| st-hold+st-live2 | /v1/messages | stackclean | 800 | 800 | yes | no |
| st-hold+st-live2 | /v1/messages | stackclean | 818 | 818 | yes | no |
| st-hold+st-live2 | /v1/messages | stackclean | 814 | 814 | yes | no |
| st-hold+st-live2 | /v1/messages | block | 71 | 140 | no | yes |
| st-hold+st-live2 | /v1/messages | block | 50 | 140 | no | yes |
| st-hold+st-live2 | /v1/responses | stackclean | 826 | 826 | yes | no |
| st-hold+st-live2 | /v1/responses | stackclean | 859 | 859 | yes | no |
| st-hold+st-live2 | /v1/responses | stackclean | 807 | 807 | yes | no |
| st-hold+st-live2 | /v1/responses | block | 70 | 143 | no | yes |
| st-hold+st-live2 | /v1/responses | block | 70 | 143 | no | yes |
| st-live1+st-live2 | /v1/chat/completions | stackclean | 765 | 765 | yes | no |
| st-live1+st-live2 | /v1/chat/completions | stackclean | 823 | 823 | yes | no |
| st-live1+st-live2 | /v1/chat/completions | stackclean | 852 | 852 | yes | no |
| st-live1+st-live2 | /v1/chat/completions | block | 48 | 142 | no | yes |
| st-live1+st-live2 | /v1/chat/completions | block | 60 | 142 | no | yes |
| st-live1+st-live2 | /v1/messages | stackclean | 853 | 853 | yes | no |
| st-live1+st-live2 | /v1/messages | stackclean | 814 | 814 | yes | no |
| st-live1+st-live2 | /v1/messages | stackclean | 808 | 808 | yes | no |
| st-live1+st-live2 | /v1/messages | block | 68 | 141 | no | yes |
| st-live1+st-live2 | /v1/messages | block | 70 | 143 | no | yes |
| st-live1+st-live2 | /v1/responses | stackclean | 809 | 809 | yes | no |
| st-live1+st-live2 | /v1/responses | stackclean | 819 | 819 | yes | no |
| st-live1+st-live2 | /v1/responses | stackclean | 782 | 782 | yes | no |
| st-live1+st-live2 | /v1/responses | block | 68 | 141 | no | yes |
| st-live1+st-live2 | /v1/responses | block | 54 | 144 | no | yes |
| st-live1+st-hold | /v1/chat/completions | block | 55 | 145 | no | yes |
| st-live1+st-hold | /v1/chat/completions | block | 90 | 142 | no | yes |
| st-live1+st-hold | /v1/chat/completions | block | 49 | 143 | no | yes |
| st-live1+st-hold | /v1/chat/completions | block | 48 | 142 | no | yes |
| st-live1+st-hold | /v1/messages | block | 53 | 143 | no | yes |
| st-live1+st-hold | /v1/messages | block | 51 | 141 | no | yes |
| st-live1+st-hold | /v1/messages | block | 84 | 143 | no | yes |
| st-live1+st-hold | /v1/messages | block | 74 | 143 | no | yes |
| st-live1+st-hold | /v1/responses | block | 65 | 142 | no | yes |
| st-live1+st-hold | /v1/responses | block | 53 | 143 | no | yes |
| st-live1+st-hold | /v1/responses | block | 68 | 141 | no | yes |
| st-live1+st-hold | /v1/responses | block | 70 | 143 | no | yes |
| st-live1+st-hold | /v1/chat/completions | stackclean | 823 | 823 | yes | no |
| st-live1+st-hold | /v1/chat/completions | stackclean | 791 | 791 | yes | no |
| st-live1+st-hold | /v1/messages | stackclean | 802 | 802 | yes | no |
| st-live1+st-hold | /v1/messages | stackclean | 784 | 784 | yes | no |
| st-live1+st-hold | /v1/responses | stackclean | 786 | 786 | yes | no |
| st-live1+st-hold | /v1/responses | stackclean | 788 | 788 | yes | no |
| st-live1+st-release | /v1/chat/completions | stackclean | 810 | 810 | yes | no |
| st-live1+st-release | /v1/chat/completions | stackclean | 821 | 821 | yes | no |
| st-live1+st-release | /v1/messages | stackclean | 856 | 856 | yes | no |
| st-live1+st-release | /v1/messages | stackclean | 787 | 787 | yes | no |
| st-live1+st-release | /v1/responses | stackclean | 812 | 812 | yes | no |
| st-live1+st-release | /v1/responses | stackclean | 831 | 831 | yes | no |
| cg-live1+cg-buffered | /v1/chat/completions | stackclean | 931 | 767 | no | no |
| cg-live1+cg-buffered | /v1/chat/completions | stackclean | 1000 | 807 | no | no |
| cg-live1+cg-buffered | /v1/chat/completions | block | 0 | 142 | no | no |
| cg-live1+cg-buffered | /v1/messages | stackclean | 783 | 783 | yes | no |
| cg-live1+cg-buffered | /v1/messages | stackclean | 781 | 781 | yes | no |
| cg-live1+cg-buffered | /v1/messages | block | 0 | 145 | no | no |
| cg-live1+cg-buffered | /v1/responses | stackclean | 826 | 826 | yes | no |
| cg-live1+cg-buffered | /v1/responses | stackclean | 777 | 777 | yes | no |
| cg-live1+cg-buffered | /v1/responses | block | 0 | 143 | no | no |
| cg-live1+cg-release | /v1/chat/completions | stackclean | 167 | 753 | no | no |
| cg-live1+cg-release | /v1/chat/completions | stackclean | 159 | 787 | no | no |
| cg-live1+cg-release | /v1/chat/completions | block | 25 | 80 | no | no |
| cg-live1+cg-release | /v1/messages | stackclean | 769 | 769 | yes | no |
| cg-live1+cg-release | /v1/messages | stackclean | 832 | 832 | yes | no |
| cg-live1+cg-release | /v1/messages | block | 32 | 128 | no | no |
| cg-live1+cg-release | /v1/responses | stackclean | 840 | 840 | yes | no |
| cg-live1+cg-release | /v1/responses | stackclean | 790 | 790 | yes | no |
| cg-live1+cg-release | /v1/responses | block | 41 | 142 | no | no |
| cg-buffered+cg-live2 | /v1/chat/completions | stackclean | 771 | 771 | yes | no |
| cg-buffered+cg-live2 | /v1/chat/completions | stackclean | 830 | 830 | yes | no |
| cg-buffered+cg-live2 | /v1/chat/completions | block | 0 | 142 | no | no |
| cg-buffered+cg-live2 | /v1/messages | stackclean | 814 | 814 | yes | no |
| cg-buffered+cg-live2 | /v1/messages | stackclean | 807 | 807 | yes | no |
| cg-buffered+cg-live2 | /v1/messages | block | 0 | 142 | no | no |
| cg-buffered+cg-live2 | /v1/responses | stackclean | 825 | 825 | yes | no |
| cg-buffered+cg-live2 | /v1/responses | stackclean | 808 | 808 | yes | no |
| cg-buffered+cg-live2 | /v1/responses | block | 0 | 143 | no | no |
| cg-live1+cg-live2 | /v1/chat/completions | stackclean | 806 | 806 | yes | no |
| cg-live1+cg-live2 | /v1/chat/completions | stackclean | 794 | 794 | yes | no |
| cg-live1+cg-live2 | /v1/chat/completions | block | 53 | 143 | no | yes |
| cg-live1+cg-live2 | /v1/messages | stackclean | 832 | 832 | yes | no |
| cg-live1+cg-live2 | /v1/messages | stackclean | 836 | 836 | yes | no |
| cg-live1+cg-live2 | /v1/messages | block | 49 | 143 | no | yes |
| cg-live1+cg-live2 | /v1/responses | stackclean | 797 | 797 | yes | no |
| cg-live1+cg-live2 | /v1/responses | stackclean | 827 | 827 | yes | no |
| cg-live1+cg-live2 | /v1/responses | block | 43 | 140 | no | yes |
| cg-mask+cg-buffered | /v1/chat/completions | stackclean | 836 | 808 | no | no |
| cg-mask+cg-buffered | /v1/chat/completions | stackclean | 794 | 772 | no | no |
| cg-mask+cg-buffered | /v1/chat/completions | stackclean | 858 | 832 | no | no |
| cg-mask+cg-release | /v1/chat/completions | stackclean | 853 | 825 | no | no |
| cg-mask+cg-release | /v1/chat/completions | stackclean | 841 | 811 | no | no |
| cg-mask+cg-release | /v1/chat/completions | stackclean | 863 | 839 | no | no |
| cg-mask+cg-live2 | /v1/chat/completions | stackclean | 816 | 788 | no | no |
| cg-mask+cg-live2 | /v1/chat/completions | stackclean | 817 | 797 | no | no |
| cg-mask+cg-live2 | /v1/chat/completions | stackclean | 875 | 847 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/chat/completions | block | 0 | 142 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/chat/completions | block | 0 | 127 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/chat/completions | block | 75 | 142 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/messages | block | 0 | 142 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/messages | block | 0 | 141 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/messages | block | 0 | 142 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/responses | block | 0 | 127 | no | no |
| cg-ctx-live+cg-ctx-hold | /v1/responses | block | 60 | 142 | no | yes |
| cg-ctx-live+cg-ctx-hold | /v1/responses | block | 0 | 142 | no | no |

## Reply text the client got and the spend row logged, clean prompts

| Side | Guardrails | Endpoint | Client text | Logged text | Client chars | Logged chars | OpenAI sent |
|---|---|---|---|---|---|---|---|
| head | cg-maskbo | /v1/chat/completions | sent | other | 810 | 990 | 810 |
| head | cg-maskbo | /v1/chat/completions | sent | other | 764 | 947 | 764 |
| head | cg-maskbo | /v1/chat/completions | sent | other | 840 | 1024 | 840 |
| head | cg-maskbo | /v1/messages | sent | sent | 789 | 789 | 789 |
| head | cg-maskbo | /v1/messages | sent | sent | 775 | 775 | 775 |
| head | cg-maskbo | /v1/messages | sent | sent | 821 | 821 | 821 |
| head | cg-maskbo | /v1/responses | sent | sent | 786 | 786 | 786 |
| head | cg-maskbo | /v1/responses | sent | sent | 815 | 815 | 815 |
| head | cg-maskbo | /v1/responses | sent | sent | 871 | 871 | 871 |
| head | cg-maskbo+cg-buffered | /v1/chat/completions | other | other | 1060 | 1060 | 847 |
| head | cg-maskbo+cg-buffered | /v1/chat/completions | other | other | 927 | 927 | 754 |
| head | cg-maskbo+cg-buffered | /v1/chat/completions | other | other | 1007 | 1007 | 812 |
| head | cg-maskbo+cg-buffered | /v1/messages | sent | sent | 802 | 802 | 802 |
| head | cg-maskbo+cg-buffered | /v1/messages | sent | sent | 806 | 806 | 806 |
| head | cg-maskbo+cg-buffered | /v1/messages | sent | sent | 798 | 798 | 798 |
| head | cg-maskbo+cg-buffered | /v1/responses | sent | sent | 828 | 828 | 828 |
| head | cg-maskbo+cg-buffered | /v1/responses | sent | sent | 846 | 846 | 846 |
| head | cg-maskbo+cg-buffered | /v1/responses | sent | sent | 783 | 783 | 783 |
| head | cg-maskbo+cg-release | /v1/chat/completions | other | other | 631 | 631 | 789 |
| head | cg-maskbo+cg-release | /v1/chat/completions | other | other | 581 | 581 | 807 |
| head | cg-maskbo+cg-release | /v1/chat/completions | other | other | 654 | 654 | 866 |
| head | cg-maskbo+cg-release | /v1/messages | sent | sent | 838 | 838 | 838 |
| head | cg-maskbo+cg-release | /v1/messages | sent | sent | 804 | 804 | 804 |
| head | cg-maskbo+cg-release | /v1/messages | sent | sent | 779 | 779 | 779 |
| head | cg-maskbo+cg-release | /v1/responses | sent | sent | 750 | 750 | 750 |
| head | cg-maskbo+cg-release | /v1/responses | sent | sent | 826 | 826 | 826 |
| head | cg-maskbo+cg-release | /v1/responses | sent | sent | 826 | 826 | 826 |
| head | cg-maskbo+cg-live2 | /v1/chat/completions | sent | other | 831 | 1055 | 831 |
| head | cg-maskbo+cg-live2 | /v1/chat/completions | sent | other | 820 | 997 | 820 |
| head | cg-maskbo+cg-live2 | /v1/chat/completions | sent | other | 756 | 910 | 756 |
| head | cg-maskbo+cg-live2 | /v1/messages | sent | sent | 824 | 824 | 824 |
| head | cg-maskbo+cg-live2 | /v1/messages | sent | sent | 813 | 813 | 813 |
| head | cg-maskbo+cg-live2 | /v1/messages | sent | sent | 863 | 863 | 863 |
| head | cg-maskbo+cg-live2 | /v1/responses | sent | sent | 771 | 771 | 771 |
| head | cg-maskbo+cg-live2 | /v1/responses | sent | sent | 781 | 781 | 781 |
| head | cg-maskbo+cg-live2 | /v1/responses | sent | sent | 828 | 828 | 828 |
| head | zs-unset | /v1/chat/completions | sent | sent | 790 | 790 | 790 |
| head | zs-unset | /v1/chat/completions | sent | sent | 817 | 817 | 817 |
| head | zs-unset | /v1/messages | sent | sent | 789 | 789 | 789 |
| head | zs-unset | /v1/messages | sent | sent | 837 | 837 | 837 |
| head | zs-unset | /v1/messages | sent | sent | 799 | 799 | 799 |
| head | zs-unset | /v1/responses | sent | sent | 779 | 779 | 779 |
| head | zs-unset | /v1/responses | sent | sent | 819 | 819 | 819 |
| head | zs-unset | /v1/responses | sent | sent | 853 | 853 | 853 |
| head | cg-live1 | /v1/chat/completions | sent | sent | 818 | 818 | 818 |
| head | cg-live1 | /v1/chat/completions | sent | sent | 830 | 830 | 830 |
| head | cg-live1 | /v1/chat/completions | sent | sent | 835 | 835 | 835 |
| head | cg-live1 | /v1/messages | sent | sent | 809 | 809 | 809 |
| head | cg-live1 | /v1/messages | sent | sent | 800 | 800 | 800 |
| head | cg-live1 | /v1/messages | sent | sent | 857 | 857 | 857 |
| head | cg-live1 | /v1/responses | sent | sent | 778 | 778 | 778 |
| head | cg-live1 | /v1/responses | sent | sent | 817 | 817 | 817 |
| head | cg-live1 | /v1/responses | sent | sent | 822 | 822 | 822 |
| head | st-live1+st-hold | /v1/chat/completions | sent | sent | 863 | 863 | 863 |
| head | st-live1+st-hold | /v1/chat/completions | sent | sent | 763 | 763 | 763 |
| head | st-live1+st-hold | /v1/chat/completions | sent | sent | 806 | 806 | 806 |
| head | st-live1+st-hold | /v1/messages | sent | sent | 790 | 790 | 790 |
| head | st-live1+st-hold | /v1/messages | sent | sent | 855 | 855 | 855 |
| head | st-live1+st-hold | /v1/messages | sent | sent | 831 | 831 | 831 |
| head | st-live1+st-hold | /v1/responses | sent | sent | 810 | 810 | 810 |
| head | st-live1+st-hold | /v1/responses | sent | sent | 817 | 817 | 817 |
| head | st-live1+st-hold | /v1/responses | sent | sent | 811 | 811 | 811 |
| head | st-live1+st-live2 | /v1/chat/completions | sent | sent | 833 | 833 | 833 |
| head | st-live1+st-live2 | /v1/chat/completions | sent | sent | 814 | 814 | 814 |
| head | st-live1+st-live2 | /v1/chat/completions | sent | sent | 787 | 787 | 787 |
| head | st-live1+st-live2 | /v1/messages | sent | sent | 799 | 799 | 799 |
| head | st-live1+st-live2 | /v1/messages | sent | sent | 821 | 821 | 821 |
| head | st-live1+st-live2 | /v1/messages | sent | sent | 828 | 828 | 828 |
| head | st-live1+st-live2 | /v1/responses | sent | sent | 831 | 831 | 831 |
| head | st-live1+st-live2 | /v1/responses | sent | sent | 811 | 811 | 811 |
| head | st-live1+st-live2 | /v1/responses | sent | sent | 816 | 816 | 816 |
| head | cg-live1+cg-buffered | /v1/chat/completions | sent | sent | 808 | 808 | 808 |
| head | cg-live1+cg-buffered | /v1/chat/completions | sent | sent | 835 | 835 | 835 |
| head | cg-live1+cg-buffered | /v1/chat/completions | sent | sent | 803 | 803 | 803 |
| head | cg-live1+cg-buffered | /v1/messages | sent | sent | 827 | 827 | 827 |
| head | cg-live1+cg-buffered | /v1/messages | sent | sent | 815 | 815 | 815 |
| head | cg-live1+cg-buffered | /v1/messages | sent | sent | 817 | 817 | 817 |
| head | cg-live1+cg-buffered | /v1/responses | sent | sent | 815 | 815 | 815 |
| head | cg-live1+cg-buffered | /v1/responses | sent | sent | 810 | 810 | 810 |
| head | cg-live1+cg-buffered | /v1/responses | sent | sent | 799 | 799 | 799 |
| head | zs-unset | /v1/chat/completions | sent | sent | 816 | 816 | 816 |
| base | cg-maskbo | /v1/chat/completions | sent | other | 851 | 1048 | 851 |
| base | cg-maskbo | /v1/chat/completions | sent | other | 819 | 1008 | 819 |
| base | cg-maskbo | /v1/chat/completions | sent | other | 765 | 959 | 765 |
| base | cg-maskbo | /v1/messages | sent | sent | 788 | 788 | 788 |
| base | cg-maskbo | /v1/messages | sent | sent | 859 | 859 | 859 |
| base | cg-maskbo | /v1/messages | sent | sent | 821 | 821 | 821 |
| base | cg-maskbo | /v1/responses | sent | sent | 819 | 819 | 819 |
| base | cg-maskbo | /v1/responses | sent | sent | 811 | 811 | 811 |
| base | cg-maskbo | /v1/responses | sent | sent | 819 | 819 | 819 |
| base | cg-maskbo+cg-buffered | /v1/chat/completions | other | other | 987 | 987 | 785 |
| base | cg-maskbo+cg-buffered | /v1/chat/completions | other | other | 997 | 997 | 817 |
| base | cg-maskbo+cg-buffered | /v1/chat/completions | other | other | 956 | 956 | 805 |
| base | cg-maskbo+cg-buffered | /v1/messages | sent | sent | 824 | 824 | 824 |
| base | cg-maskbo+cg-buffered | /v1/messages | sent | sent | 796 | 796 | 796 |
| base | cg-maskbo+cg-buffered | /v1/messages | sent | sent | 810 | 810 | 810 |
| base | cg-maskbo+cg-buffered | /v1/responses | sent | sent | 794 | 794 | 794 |
| base | cg-maskbo+cg-buffered | /v1/responses | sent | sent | 854 | 854 | 854 |
| base | cg-maskbo+cg-buffered | /v1/responses | sent | sent | 813 | 813 | 813 |
| base | cg-maskbo+cg-release | /v1/chat/completions | other | other | 174 | 174 | 833 |
| base | cg-maskbo+cg-release | /v1/chat/completions | other | other | 195 | 195 | 752 |
| base | cg-maskbo+cg-release | /v1/chat/completions | other | other | 180 | 180 | 831 |
| base | cg-maskbo+cg-release | /v1/messages | sent | sent | 798 | 798 | 798 |
| base | cg-maskbo+cg-release | /v1/messages | sent | sent | 835 | 835 | 835 |
| base | cg-maskbo+cg-release | /v1/messages | sent | sent | 813 | 813 | 813 |
| base | cg-maskbo+cg-release | /v1/responses | sent | sent | 833 | 833 | 833 |
| base | cg-maskbo+cg-release | /v1/responses | sent | sent | 847 | 847 | 847 |
| base | cg-maskbo+cg-release | /v1/responses | sent | sent | 834 | 834 | 834 |
| base | cg-maskbo+cg-live2 | /v1/chat/completions | sent | other | 828 | 1188 | 828 |
| base | cg-maskbo+cg-live2 | /v1/chat/completions | sent | other | 749 | 1081 | 749 |
| base | cg-maskbo+cg-live2 | /v1/chat/completions | sent | other | 835 | 1265 | 835 |
| base | cg-maskbo+cg-live2 | /v1/messages | sent | sent | 832 | 832 | 832 |
| base | cg-maskbo+cg-live2 | /v1/messages | sent | sent | 790 | 790 | 790 |
| base | cg-maskbo+cg-live2 | /v1/messages | sent | sent | 792 | 792 | 792 |
| base | cg-maskbo+cg-live2 | /v1/responses | sent | sent | 767 | 767 | 767 |
| base | cg-maskbo+cg-live2 | /v1/responses | sent | sent | 757 | 757 | 757 |
| base | cg-maskbo+cg-live2 | /v1/responses | sent | sent | 856 | 856 | 856 |
| base | zs-unset | /v1/chat/completions | sent | other | 793 | 976 | 793 |
| base | zs-unset | /v1/chat/completions | sent | other | 849 | 1047 | 849 |
| base | zs-unset | /v1/chat/completions | sent | other | 790 | 940 | 790 |
| base | zs-unset | /v1/messages | sent | sent | 807 | 807 | 807 |
| base | zs-unset | /v1/messages | sent | sent | 808 | 808 | 808 |
| base | zs-unset | /v1/messages | sent | sent | 814 | 814 | 814 |
| base | zs-unset | /v1/responses | sent | sent | 765 | 765 | 765 |
| base | zs-unset | /v1/responses | sent | sent | 821 | 821 | 821 |
| base | zs-unset | /v1/responses | sent | sent | 794 | 794 | 794 |
| base | cg-live1 | /v1/chat/completions | sent | other | 795 | 995 | 795 |
| base | cg-live1 | /v1/chat/completions | sent | other | 812 | 964 | 812 |
| base | cg-live1 | /v1/chat/completions | sent | other | 760 | 912 | 760 |
| base | cg-live1 | /v1/messages | sent | sent | 781 | 781 | 781 |
| base | cg-live1 | /v1/messages | sent | sent | 788 | 788 | 788 |
| base | cg-live1 | /v1/messages | sent | sent | 763 | 763 | 763 |
| base | cg-live1 | /v1/responses | sent | sent | 802 | 802 | 802 |
| base | cg-live1 | /v1/responses | sent | sent | 823 | 823 | 823 |
| base | cg-live1 | /v1/responses | sent | sent | 821 | 821 | 821 |
| base | st-live1+st-hold | /v1/chat/completions | sent | other | 845 | 1197 | 845 |
| base | st-live1+st-hold | /v1/chat/completions | sent | other | 801 | 1117 | 801 |
| base | st-live1+st-hold | /v1/chat/completions | sent | other | 766 | 1054 | 766 |
| base | st-live1+st-hold | /v1/messages | sent | sent | 808 | 808 | 808 |
| base | st-live1+st-hold | /v1/messages | sent | sent | 795 | 795 | 795 |
| base | st-live1+st-hold | /v1/messages | sent | sent | 735 | 735 | 735 |
| base | st-live1+st-hold | /v1/responses | sent | sent | 812 | 812 | 812 |
| base | st-live1+st-hold | /v1/responses | sent | sent | 757 | 757 | 757 |
| base | st-live1+st-hold | /v1/responses | sent | sent | 794 | 794 | 794 |
| base | st-live1+st-live2 | /v1/chat/completions | sent | other | 786 | 1082 | 786 |
| base | st-live1+st-live2 | /v1/chat/completions | sent | other | 832 | 1182 | 832 |
| base | st-live1+st-live2 | /v1/chat/completions | sent | other | 809 | 1097 | 809 |
| base | st-live1+st-live2 | /v1/messages | sent | sent | 794 | 794 | 794 |
| base | st-live1+st-live2 | /v1/messages | sent | sent | 768 | 768 | 768 |
| base | st-live1+st-live2 | /v1/messages | sent | sent | 852 | 852 | 852 |
| base | st-live1+st-live2 | /v1/responses | sent | sent | 777 | 777 | 777 |
| base | st-live1+st-live2 | /v1/responses | sent | sent | 788 | 788 | 788 |
| base | st-live1+st-live2 | /v1/responses | sent | sent | 855 | 855 | 855 |
| base | cg-live1+cg-buffered | /v1/chat/completions | other | other | 913 | 913 | 747 |
| base | cg-live1+cg-buffered | /v1/chat/completions | other | other | 1025 | 1025 | 852 |
| base | cg-live1+cg-buffered | /v1/chat/completions | other | other | 914 | 914 | 765 |
| base | cg-live1+cg-buffered | /v1/messages | sent | sent | 810 | 810 | 810 |
| base | cg-live1+cg-buffered | /v1/messages | sent | sent | 832 | 832 | 832 |
| base | cg-live1+cg-buffered | /v1/messages | sent | sent | 836 | 836 | 836 |
| base | cg-live1+cg-buffered | /v1/responses | sent | sent | 844 | 844 | 844 |
| base | cg-live1+cg-buffered | /v1/responses | sent | sent | 777 | 777 | 777 |
| base | cg-live1+cg-buffered | /v1/responses | sent | sent | 760 | 760 | 760 |
